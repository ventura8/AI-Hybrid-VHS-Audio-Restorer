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
from contextlib import contextmanager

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
_LOADING = {}
_HOLD = {"all": False}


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


def _load_with_retry(name, build_and_load, *, active=None):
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
        release(force=True, keep=active)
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
    for link in oom_report.exception_chain(exc):
        traceback.clear_frames(link.__traceback__)


def get(key, call, build_and_load):
    """The separator for `key` aimed at `call` (`(output_dir, threshold)`): the cached one, or `build_and_load()`'s,
    cached when enabled."""
    if not enabled():
        return _load_with_retry(key[0], build_and_load)
    held = _take(key)
    if held is not None:
        log_msg(f"    [AI] Reusing the loaded model: {key[0]}")
        return retarget(held, *call)
    return _load_once(key, call, build_and_load)


def _take(key):
    """The cached separator of `key`, moved to the newest slot, or None."""
    with _LOCK:
        separator = _ENTRIES.pop(key, None)
        if separator is not None:
            _ENTRIES[key] = separator
        return separator


def _load_once(key, call, build_and_load):
    """Loads `key` once: a second caller waits for the first load."""
    waiter = _begin_load(key)
    if waiter is not None:
        waiter.wait()
        held = _take(key)
        return retarget(held, *call) if held is not None else _load_once(key, call, build_and_load)
    try:
        separator = _load_with_retry(key[0], build_and_load)
        _store(key, separator)
        return separator
    finally:
        _end_load(key)


def _begin_load(key):
    """The Event of a load already running for `key`, or None when this caller owns the load."""
    with _LOCK:
        held = _LOADING.get(key)
        if held is not None:
            return held
        _LOADING[key] = threading.Event()
        return None


def _end_load(key):
    """Marks the load of `key` finished."""
    with _LOCK:
        event = _LOADING.pop(key, None)
    if event is not None:
        event.set()


def _store(key, separator):
    """Keeps `separator` under `key`, dropping the oldest past the cap unless a two-pass job holds every model."""
    with _LOCK:
        _ENTRIES[key] = separator
        cap = len(_ENTRIES) if _HOLD["all"] else MAX_ENTRIES
        while len(_ENTRIES) > cap:
            _ENTRIES.pop(next(iter(_ENTRIES)))


@contextmanager
def hold_job():
    """Keeps every loaded separator until `release` (one two-pass tape)."""
    previous = _HOLD["all"]
    _HOLD["all"] = True
    try:
        yield
    finally:
        _HOLD["all"] = previous


@contextmanager
def _retry_lazy_load(separator):
    """Wrap only the instance's weight loader for this call, never preprocessing, inference or export.

    audio-separator 0.49.1's VR and Demucs loaders publish weights only after a successful transfer.
    Keep the empty active separator so a recovered model can serve the next chunk.
    """
    model = getattr(separator, "model_instance", None)
    load = getattr(model, "_ensure_model_loaded", None)
    if not callable(load):
        yield
        return

    def retry(*args, **kwargs):
        name = getattr(separator, "model_filename", type(model).__name__)
        return _load_with_retry(name, lambda: load(*args, **kwargs), active=separator)

    had_override = "_ensure_model_loaded" in vars(model)
    model._ensure_model_loaded = retry
    try:
        yield
    finally:
        if had_override:
            model._ensure_model_loaded = load
        else:
            del model._ensure_model_loaded


def separate(separator, path):
    """`separator.separate(path)`; when it raises, the separator leaves the cache and the GPU's cache is emptied."""
    try:
        with _retry_lazy_load(separator):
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


def release(force=False, *, keep=None):
    """Drop held separators except an active lazy loader. A failed load always flushes the allocator."""
    with _LOCK:
        if not force and not _ENTRIES:
            return
        for key in tuple(_ENTRIES):
            if _ENTRIES[key] is not keep:
                del _ENTRIES[key]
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
