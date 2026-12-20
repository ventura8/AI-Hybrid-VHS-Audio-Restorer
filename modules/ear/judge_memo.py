"""Memos of the ear pick's (`judge`) deterministic work, kept for one two-pass run (`two_pass.run` clears them).

A screen's pass 2 judges the same source many times: each group's incumbent span and every render of the group read
against one judged source, and the whole-file check reads every provisional group's stitched tape against the whole
tape. The source side of the hiss context (R0's capture profile, the stationary anchor, the loud-frame level) depends
only on the aligned source's samples, and a verdict only on the two signals' samples, so each is keyed on the bytes it
is computed from (and the critical level) and returned as computed the first time: every reading stays bit for bit
(`tests/unit/test_judge_memo.py`). A cached verdict is handed out as a copy, so a caller cannot change the memo.
"""

import copy
import hashlib
import threading
from collections import OrderedDict

import numpy as np

MAX_ENTRIES = 64
_SOURCE = OrderedDict()
_VERDICT = OrderedDict()
_WAV = OrderedDict()
_LOCK = threading.Lock()


def clear():
    """Forgets every memo (one run's sources are not the next run's)."""
    with _LOCK:
        _SOURCE.clear()
        _VERDICT.clear()
        _WAV.clear()


def digest(*arrays):
    """A key over the dtype, shape and bytes of each of `arrays`."""
    sha = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        sha.update(f"{array.dtype.str}{array.shape}".encode())
        # The array's own buffer, not a `tobytes()` copy of it (a whole tape twice over on a long group).
        sha.update(array.reshape(-1).view(np.uint8))
    return sha.hexdigest()


def source_side(key, compute):
    """`compute()` for `key`, computed once."""
    return _remember(_SOURCE, key, compute, wait=True)


def source_wav(key, compute):
    """The mono source of `key`, read once per run; a copy, so a caller may widen it."""
    found = _remember(_WAV, key, compute, wait=True)
    audio, rate = found
    return audio.copy(), rate


def verdict(key, compute):
    """A copy of `compute()`'s verdict for `key`, computed once."""
    return copy.deepcopy(_remember(_VERDICT, key, compute, wait=False))


def _remember(memo, key, compute, wait):
    """`compute()` for `key`. `wait` holds the lock through the compute, so a source is read once."""
    if wait:
        return _remember_wait(memo, key, compute)
    return _remember_free(memo, key, compute)


def _remember_wait(memo, key, compute):
    """Lookup or compute under the lock."""
    with _LOCK:
        if key in memo:
            memo.move_to_end(key)
            return memo[key]
        value = memo[key] = compute()
        _trim(memo)
        return value


def _remember_free(memo, key, compute):
    """Lookup under the lock; compute outside it so two verdicts can run together."""
    held = _cached(memo, key)
    if held is not None:
        return held
    value = compute()
    return _store(memo, key, value)


def _cached(memo, key):
    """The memoised value of `key`, or None."""
    with _LOCK:
        if key not in memo:
            return None
        memo.move_to_end(key)
        return memo[key]


def _store(memo, key, value):
    """Stores `value` unless another thread already did; returns the kept value."""
    with _LOCK:
        if key in memo:
            memo.move_to_end(key)
            return memo[key]
        memo[key] = value
        _trim(memo)
        return value


def _trim(memo):
    """Drops the oldest entries past `MAX_ENTRIES`."""
    while len(memo) > MAX_ENTRIES:
        memo.popitem(last=False)
