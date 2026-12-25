"""The shared model store: a per-model inter-process lock, and a purge that deletes only a file that is really bad.

Every child of a parallel batch builds its own `Separator` on the same `models/` directory. Until v1.5.2 any load
failure purged the checkpoint: an out-of-memory error in one child (audio-separator wraps it in "the model file is
corrupt ... please try deleting it") deleted the good 913 MB file under the others, which then downloaded it at once
and collided on the rename (2026-11-29, 2026-12-02). Now a file is deleted only when it fails audio-separator's
published SHA-256 (`audio_separator/model-checksums.json`) or is empty, and verify, delete, download and the load from
disk all run under `models/<name>.lock`, so one child downloads and the others find the verified file. An
out-of-memory failure goes to `memory_guard.reraise_unrecoverable`, which fails a batch child's file so the batch
restores it alone. The bytes on disk and the render are unchanged.
"""

import hashlib
import json
import logging
import time
from contextlib import contextmanager
from functools import lru_cache
from importlib import resources
from pathlib import Path

from filelock import FileLock, Timeout

from . import oom_report
from .memory_guard import reraise_unrecoverable

logger = logging.getLogger(__name__)

CHUNK = 1 << 20
# How long a child waits for another child's verify, download and load of the same model before failing its file.
LOCK_TIMEOUT_S = 1800.0
# A wait longer than this is logged as a WARNING naming the model.
LOCK_WARN_AFTER_S = 60.0


@lru_cache(maxsize=1)
def published_checksums():
    """audio-separator's published SHA-256 per model file name; empty when the package or its table is missing."""
    try:
        text = resources.files("audio_separator").joinpath("model-checksums.json").read_text(encoding="utf-8")
    except (ModuleNotFoundError, OSError):
        return {}
    return dict(json.loads(text).get("sha256", {}))


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def is_corrupt(path):
    """Whether the file exists and is empty or fails its published checksum. A file with no published checksum
    is never called corrupt: nothing proves it."""
    path = Path(path)
    if not path.is_file():
        return False
    if path.stat().st_size == 0:
        return True
    expected = published_checksums().get(path.name)
    return expected is not None and _sha256(path) != expected


def store_path(models_dir, name):
    """The model's path inside the store, or None when the name would leave it (absolute, `..`, a subfolder)."""
    store = Path(models_dir).resolve()
    candidate = (store / name).resolve()
    return candidate if candidate.parent == store else None


@contextmanager
def model_lock(models_dir, name, log):
    """Holds `models/<name>.lock` across processes (and threads) for the block."""
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    lock_path = Path(models_dir) / f"{Path(name).name}.lock"
    lock = FileLock(str(lock_path))
    started = time.monotonic()
    try:
        lock.acquire(timeout=LOCK_TIMEOUT_S)
    except Timeout as exc:
        raise TimeoutError(
            f"Timed out after {LOCK_TIMEOUT_S:.0f} s waiting for '{lock_path}': another process still holds model '{name}'."
        ) from exc
    waited = time.monotonic() - started
    if waited > LOCK_WARN_AFTER_S:
        log(f"    [Warning] Waited {waited:.0f} s for model '{name}': another process held {lock_path}.", level="WARNING")
    try:
        yield
    finally:
        lock.release()


def _unjudged(path):
    """A non-empty file with no published checksum: nothing proves it good or bad."""
    return path.is_file() and path.stat().st_size > 0 and path.name not in published_checksums()


def purge_if_corrupt(models_dir, name, log):
    """Deletes the store's copy of `name` when it is corrupt; returns whether a reload is worth it: True when it
    deleted the file, or when the file has no published checksum (kept, loaded once more, as before v1.5.2)."""
    candidate = store_path(models_dir, name)
    if candidate is None:
        log(f"    [Warning] Refusing to purge '{name}': not a file in the model store.", is_error=True)
        return False
    if _unjudged(candidate):
        log(f"    [Warning] Model '{name}' has no published checksum; keeping it and loading once more.", is_error=True)
        return True
    if not is_corrupt(candidate):
        return False
    log(f"    [Warning] Model '{name}' fails its published checksum. Deleting to re-download...", is_error=True)
    try:
        candidate.unlink()
    except OSError as exc:
        logger.warning("Could not delete corrupt model file %s: %s", candidate, exc)
        return False
    return True


def load(load_fn, models_dir, name, purge, log):
    """Runs `load_fn` (verify, download, load from disk) under the model's lock. A failure loads once more only
    when `purge` (`purge_if_corrupt`, re-checked here under the lock) deleted a corrupt file or found no checksum to
    judge it by, or on a download or network error; out of memory, or any other failure on a verified file, raises
    and keeps the file. Waiting more than `LOCK_TIMEOUT_S` for the lock raises `TimeoutError`."""
    with model_lock(models_dir, name, log):
        try:
            oom_report.load_model_or_purge(load_fn, name, purge, log)
        except MemoryError as exc:
            reraise_unrecoverable(exc)
            raise
