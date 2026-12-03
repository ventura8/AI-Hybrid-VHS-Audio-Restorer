"""Per-sample gain curves built one block at a time, equal to the whole-tape curve bit for bit.

The plosive tamer, the sibilant guard and the pause floor each smooth a per-sample gain
with a Hann kernel over the edge-padded curve. Built for the whole tape that is several
float64 arrays of the tape's length: about 20 GB passing through and 5 GB held at 4 h
(the long-tape memory audit of 2026-12-03). A `BlockedCurve` keeps only the rule
that gives the raw curve at any sample and smooths the span a block asks for, read
with the kernel's reach on each side and the edge padding taken as clamped indices.

Each smoothed sample is the same length-`ramp` dot product of the same inputs either
way, so `curve[a:b]` equals `whole[a:b]` exactly (`tests/unit/test_blocked_curve.py`).
"""

import numpy as np


def hann_kernel(ramp):
    """The normalised Hann smoothing kernel of `ramp` taps the three stages use."""
    kernel = np.hanning(ramp + 2)[1:-1]
    return kernel / kernel.sum()


def interp_at(samples, centres, values):
    """`np.interp(samples, centres, values)` read on only the centres that bracket `samples`.

    `samples` must be sorted. The bracketing pair of every sample, and the end values past
    either end, are those of the whole table, so the result is the same to the bit.
    """
    first = max(int(np.searchsorted(centres, samples[0], side="right")) - 1, 0)
    last = min(int(np.searchsorted(centres, samples[-1], side="right")) + 1, len(centres))
    return np.interp(samples, centres[first:last], values[first:last])


class BlockedCurve:
    """A smoothed per-sample curve of `length` samples whose slices are built on demand.

    `raw(indices)` gives the unsmoothed curve at sorted sample indices within [0, length);
    the curve is `raw` edge-padded by `ramp`, convolved ('same') with the Hann kernel and
    cut back to `length`, then every value within 1e-9 of `snap` set to exactly `snap`.
    """

    def __init__(self, raw, length, ramp, snap):
        self.raw = raw
        self.length = int(length)
        self.kernel = hann_kernel(ramp)
        self.snap = snap

    def __len__(self):
        return self.length

    def __getitem__(self, span):
        start, stop, _step = span.indices(self.length)
        return self.block(start, max(start, stop))

    def __array__(self, dtype=None, copy=None):
        del copy
        whole = self.block(0, self.length)
        return whole if dtype is None else whole.astype(dtype)

    def block(self, start, stop):
        """The smoothed curve over [start, stop)."""
        if stop <= start:
            return np.zeros(0, dtype=np.float64)
        taps = len(self.kernel)
        half = (taps - 1) // 2
        indices = np.clip(np.arange(start + half - (taps - 1), stop + half), 0, self.length - 1)
        smoothed = np.convolve(self.raw(indices), self.kernel, mode="valid")
        smoothed[np.abs(smoothed - self.snap) < 1e-9] = self.snap
        return smoothed
