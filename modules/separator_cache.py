"""The audio-separator model kept loaded between renders of one file (`separator_cache_enable`).

Two-pass renders the same neural model for each group, the other engine's render and the incumbent; building the
separator and loading its weights cost 10-15 s each time. With the switch on, a loaded separator is kept in this
process, keyed by its model file, its normalization threshold and every constructor and batch parameter
(`processing._separator_params`), and pointed at each call's output folder. The cache holds at most `MAX_ENTRIES`
separators and is emptied at the end of every file (`release`), in a batch child too, since each child restores one.

A warm model renders byte for byte what a cold one does (2026-12-02, docs/configuration.md, "Model cache").
"""

import os
import threading

from . import config as cfg
from .utils import log_msg

MAX_ENTRIES = 2

_LOCK = threading.Lock()
_ENTRIES = {}


def enabled():
    """Whether loaded separators are kept between renders."""
    return bool(getattr(cfg, "SEPARATOR_CACHE_ENABLE", False))


def cache_key(model_name, params):
    """The key of a separator loaded with `model_name` from `params` (its constructor arguments, the output folder
    left out: it is set per call)."""
    return (str(model_name),) + tuple(sorted((name, repr(value)) for name, value in params.items() if name != "output_dir"))


def retarget(separator, output_dir):
    """Points a loaded separator, and the model instance it built at load time, at `output_dir`."""
    folder = str(output_dir)
    os.makedirs(folder, exist_ok=True)
    separator.output_dir = folder
    instance = getattr(separator, "model_instance", None)
    if instance is not None:
        instance.output_dir = folder
    return separator


def get(key, output_dir, build_and_load):
    """The separator for `key` aimed at `output_dir`: the cached one, or `build_and_load()`'s, cached when enabled."""
    if not enabled():
        return build_and_load()
    with _LOCK:
        separator = _ENTRIES.pop(key, None)
        if separator is not None:
            _ENTRIES[key] = separator
            log_msg(f"    [AI] Reusing the loaded model: {key[0]}")
            return retarget(separator, output_dir)
    separator = build_and_load()
    with _LOCK:
        _ENTRIES[key] = separator
        while len(_ENTRIES) > MAX_ENTRIES:
            _ENTRIES.pop(next(iter(_ENTRIES)))
    return separator


def size():
    """The number of separators held."""
    return len(_ENTRIES)


def release():
    """Drops every held separator and returns the GPU memory they held; a no-op when nothing is held."""
    with _LOCK:
        if not _ENTRIES:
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
