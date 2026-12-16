"""The audio-separator model kept loaded between renders of one file (`separator_cache_enable`).

Two-pass renders the same neural model for each group, the other engine's render and the incumbent; building the
separator and loading its weights cost a few seconds each time. With the switch on, a loaded separator is kept in this
process, keyed by its model file and every constructor and batch parameter fixed at load
(`processing._separator_params`), and pointed at each call's output folder and normalization threshold (both read at
separation time, so a whole-file and a chunked call share one loaded model). The cache holds at most `MAX_ENTRIES`
separators and is emptied at the end of every file (`release`), in a batch child too, since each child restores one.
A separator whose separation raised is dropped (`separate`), so a retry loads afresh rather than beside a broken one.

A warm model renders sample for sample what a cold one does (2026-12-02, docs/configuration.md, "Model cache").
"""

import os
import threading
import time
import traceback

from . import config as cfg
from . import oom_report
from .utils import log_msg

MAX_ENTRIES = 2
CUDA_WAIT_S = 15
CUDA_RETRIES = 20
# Read at separation time, so set per call rather than keyed.
PER_CALL_PARAMS = ("output_dir", "normalization_threshold")

_LOCK = threading.Lock()
_ENTRIES = {}


def enabled():
    """Whether loaded separators are kept between renders."""
    return bool(getattr(cfg, "SEPARATOR_CACHE_ENABLE", False))


def cache_key(model_name, params):
    """The key of a separator loaded with `model_name` from `params` (its constructor arguments, the per-call ones
    left out)."""
    return (str(model_name),) + tuple(sorted((name, repr(value)) for name, value in params.items() if name not in PER_CALL_PARAMS))


def retarget(separator, output_dir, threshold=None):
    """Points a loaded separator, and the model instance it built at load time, at `output_dir` and `threshold`."""
    folder = str(output_dir)
    os.makedirs(folder, exist_ok=True)
    targets = [separator, getattr(separator, "model_instance", None)]
    for target in filter(None, targets):
        target.output_dir = folder
        if threshold is not None:
            target.normalization_threshold = threshold
    return separator


def _load_with_retry(name, build_and_load):
    """Retry a cold load outside both locks. Failed loader frames can hold partially loaded GPU weights."""
    first = None
    for attempt in range(CUDA_RETRIES + 1):
        try:
            return build_and_load()
        except (Exception, SystemExit) as exc:
            if not _retryable_load_error(exc):
                raise
            first = _remember_failure(first, exc)

        if attempt == CUDA_RETRIES:
            raise first
        release(force=True)
        log_msg(f"    [AI] CUDA out of memory loading {name}. Waiting {CUDA_WAIT_S}s before retry {attempt + 1}/{CUDA_RETRIES}.")
        time.sleep(CUDA_WAIT_S)


def _retryable_load_error(exc):
    """MDXC in audio-separator 0.49.1 calls sys.exit(1) inside its RuntimeError handler."""
    if isinstance(exc, SystemExit):
        error = exc.__cause__ or exc.__context__
        return exc.code == 1 and isinstance(error, RuntimeError) and oom_report.is_cuda_oom(error)
    return oom_report.is_cuda_oom(exc)


def _remember_failure(first, exc):
    _clear_load_frames(exc)
    return first or exc


def _clear_load_frames(exc):
    """Keep the original exception and stack locations without retaining tensors."""
    for _ in range(8):
        if exc is None:
            break
        traceback.clear_frames(exc.__traceback__)
        exc = exc.__cause__ or exc.__context__


def get(key, call, build_and_load):
    """The separator for `key` aimed at `call` (`(output_dir, threshold)`): the cached one, or `build_and_load()`'s,
    cached when enabled."""
    if not enabled():
        return _load_with_retry(key[0], build_and_load)
    with _LOCK:
        separator = _ENTRIES.pop(key, None)
        if separator is not None:
            _ENTRIES[key] = separator
            log_msg(f"    [AI] Reusing the loaded model: {key[0]}")
            return retarget(separator, *call)
    separator = _load_with_retry(key[0], build_and_load)
    with _LOCK:
        _ENTRIES[key] = separator
        while len(_ENTRIES) > MAX_ENTRIES:
            _ENTRIES.pop(next(iter(_ENTRIES)))
    return separator


def separate(separator, path):
    """`separator.separate(path)`; when it raises, the separator leaves the cache and the GPU's cache is emptied."""
    try:
        return separator.separate(path)
    except BaseException:
        discard(separator)
        raise


def discard(separator):
    """Drops `separator` from the cache (if held) and returns the GPU memory it may hold."""
    with _LOCK:
        for key in [key for key, held in _ENTRIES.items() if held is separator]:
            del _ENTRIES[key]
    _free_device_memory()


def size():
    """The number of separators held."""
    return len(_ENTRIES)


def release(force=False):
    """Drop held separators. After a failed load, flush the allocator even when the cache was empty."""
    with _LOCK:
        if not force and not _ENTRIES:
            return
        _ENTRIES.clear()
    _free_device_memory()


def _free_device_memory():
    import gc

    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
