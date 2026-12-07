"""The averaged spectrum the wow correction locates the line whine in, without a whole-scene float64 copy.

`scipy.signal.welch` (Hann, half overlap, constant detrend, mean average) on a scene of hours would need the scene in
float64 and its whole periodogram. Here the frames are taken in blocks of `BLOCK_FRAMES`, each block's samples cast to
float64 on their own, and the blocks' means are combined weighted by their frame counts: the same frames and the same
average, only summed in another order, so the result matches scipy's to rounding (within 1e-9 relative,
`tests/unit/test_wow_review_fixes.py`).
"""

import numpy as np
from scipy.signal import welch

BLOCK_FRAMES = 4096


def streamed_welch(samples, rate, nperseg):
    """`(freqs, psd)` as `scipy.signal.welch(samples, rate, nperseg=nperseg)` gives them, block by block."""
    hop = nperseg - nperseg // 2
    frames = (len(samples) - nperseg) // hop + 1 if len(samples) >= nperseg else 0
    if frames <= BLOCK_FRAMES:
        return welch(np.asarray(samples, dtype=np.float64), rate, nperseg=nperseg)
    total, freqs = None, None
    for first in range(0, frames, BLOCK_FRAMES):
        count = min(BLOCK_FRAMES, frames - first)
        block = np.asarray(samples[slice(first * hop, first * hop + (count - 1) * hop + nperseg)], dtype=np.float64)
        freqs, psd = welch(block, rate, nperseg=nperseg)
        total = psd * count if total is None else total + psd * count
    return freqs, total / frames
