"""Once-only publish of a verified-repair cache file, safe for planned APL and cathar at once.

`planned_apl` and `planned_cathar` run as concurrent children and share one repaired source.
A per-target `filelock` makes one caller compute; the others wait and read the published WAV.
The write goes through `hygiene.atomic_target(..., unique=True)`, so a crash leaves no partial
that reads as a finished file. A failure is stored beside the target and re-raised to every waiter.
"""

from pathlib import Path

from filelock import FileLock

LOCK_TIMEOUT_S = 3600.0


def once(target, produce, *, unchanged=None):
    """Return the published WAV or this caller's source when a previous repair kept no changes."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        return target
    with FileLock(str(_lock_path(target)), timeout=LOCK_TIMEOUT_S):
        return _cached_result(target, produce, unchanged)


def _cached_result(target, produce, unchanged):
    """Publish a no-change marker under the same lock as the repaired WAV."""
    marker = target.with_suffix(".unchanged")
    if unchanged is not None and marker.is_file():
        return unchanged
    result = _held(target, produce)
    if unchanged is not None and result == unchanged:
        marker.touch()
    return result


def _held(target, produce):
    """The cached file, a stored failure, or `produce()` under the lock."""
    if target.is_file():
        return target
    _raise_stored(target)
    try:
        produced = produce()
    except Exception as exc:
        _store_failure(target, exc)
        raise
    _clear_failure(target)
    return produced


def _lock_path(target):
    """The lock file beside `target`."""
    return Path(str(target) + ".lock")


def _fail_path(target):
    """The failure sidecar beside `target`."""
    return Path(str(target) + ".fail")


def _store_failure(target, exc):
    """Record `exc` so a waiter raises the same failure."""
    _fail_path(target).write_text(f"{type(exc).__name__}: {exc}", encoding="utf-8")


def _raise_stored(target):
    """Raise the stored failure of `target`, if any."""
    path = _fail_path(target)
    if path.is_file():
        raise RuntimeError(path.read_text(encoding="utf-8"))


def _clear_failure(target):
    """Drop a stale failure sidecar after a successful publish."""
    path = _fail_path(target)
    if path.is_file():
        path.unlink()
