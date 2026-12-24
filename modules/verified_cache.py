"""Once-only publish of a verified-repair cache file, safe for planned APL and cathar at once.

`planned_apl` and `planned_cathar` run as concurrent children and share one repaired source.
A per-target `filelock` makes one caller compute; the others wait and read the published WAV.
The write goes through `hygiene.atomic_target(..., unique=True)`, so a crash leaves no partial
that reads as a finished file. Only successful results are cached so a later caller can retry after a failure.
"""

from pathlib import Path

from filelock import FileLock

LOCK_TIMEOUT_S = 3600.0
# Named in every cached repair and planned render stamp: raise it when verified repair can write other samples.
# 2: events moved by the azimuth delay, and repairs that leave new clicks beside them undone.
REVISION = "verified-repair-v2"


def once(target, produce, *, unchanged=None):
    """Return the published WAV or this caller's source when a previous repair kept no changes."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        return target
    with FileLock(str(_lock_path(target)), timeout=LOCK_TIMEOUT_S):
        if target.is_file():
            return target
        return _cached_result(target, produce, unchanged)


def _cached_result(target, produce, unchanged):
    """Publish a no-change marker under the same lock as the repaired WAV."""
    marker = target.with_suffix(".unchanged")
    if unchanged is not None and marker.is_file():
        return unchanged
    result = produce()
    if unchanged is not None and result == unchanged:
        marker.touch()
    return result


def _lock_path(target):
    """The lock file beside `target`."""
    return Path(str(target) + ".lock")
