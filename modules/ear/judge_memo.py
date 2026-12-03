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
from collections import OrderedDict

import numpy as np

MAX_ENTRIES = 64
_SOURCE = OrderedDict()
_VERDICT = OrderedDict()


def clear():
    """Forgets every memo (one run's sources are not the next run's)."""
    _SOURCE.clear()
    _VERDICT.clear()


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
    return _remember(_SOURCE, key, compute)


def verdict(key, compute):
    """A copy of `compute()`'s verdict for `key`, computed once."""
    return copy.deepcopy(_remember(_VERDICT, key, compute))


def _remember(memo, key, compute):
    if key in memo:
        memo.move_to_end(key)
        return memo[key]
    value = memo[key] = compute()
    while len(memo) > MAX_ENTRIES:
        memo.popitem(last=False)
    return value
