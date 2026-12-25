"""The sha256 of a file's bytes, read once per path stamp in a two-pass run (`modules/two_pass.py` clears it)."""

import hashlib
import threading
from pathlib import Path

_SHA_LOCK = threading.Lock()
_SHA_MEMO = {}


def clear():
    """Forgets every hash: a new run starts."""
    with _SHA_LOCK:
        _SHA_MEMO.clear()


def file_sha256(path):
    """The sha256 of `path`'s bytes, streamed, once per path stamp in this run."""
    stamp = _sha_stamp(path)
    held = _sha_held(stamp)
    if held is not None:
        return held
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    value = digest.hexdigest()
    if stamp is not None:
        _sha_store(stamp, value)
    return value


def _sha_held(stamp):
    """The memoised sha256 of `stamp`, or None."""
    if stamp is None:
        return None
    with _SHA_LOCK:
        return _SHA_MEMO.get(stamp)


def _sha_store(stamp, value):
    """Keeps `value` for `stamp`."""
    with _SHA_LOCK:
        _SHA_MEMO[stamp] = value


def _sha_stamp(path):
    """`(path, mtime_ns, size)` of `path`, or None when it cannot be stated."""
    try:
        info = Path(path).stat()
    except OSError:
        return None
    return (str(path), info.st_mtime_ns, info.st_size)
