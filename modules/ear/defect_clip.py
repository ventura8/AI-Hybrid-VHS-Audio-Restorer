"""Audible clipping residual: a remaining flat-top whose missing overshoot clears the masked threshold.

Pass 1 maps a clip as a flat-top run (`modules/defect_levels.py`). The residual is the overshoot
still missing after a render: a parabola through the run's edges, as the detector's depth. That
missing crest is scored against the programme's masked threshold (`auditory.band_nmr`), the same
model the click reading uses. A restored crest that still sits on the plateau keeps its residual;
a crest rebuilt past the plateau reads none.
"""

import numpy as np

from modules import defect_levels
from modules.ear import auditory

POWER_FLOOR = 1e-20


def clip_excess(signal, event, rate, offset_db):
    """dB of audible missing overshoot on `event`'s span; 0 when no flat-top remains or the crest is masked."""
    samples = np.asarray(signal, dtype=np.float64)
    runs = remaining_runs(samples, event)
    if not runs:
        return 0.0
    missing = missing_overshoot(samples, runs)
    return max(0.0, _nmr_db(samples, missing, event, rate, offset_db))


def remaining_runs(samples, event):
    """The flat-top runs still inside `event`'s span, as `(lo, hi)` in `samples`."""
    start, stop = int(event["start"]), int(event["end"])
    piece = samples[start:stop]
    if len(piece) < defect_levels.CLIP_MIN_RUN:
        return []
    peaks = (float(np.max(samples)), float(max(-np.min(samples), 0.0)))
    runs = _runs(defect_levels.plateau(piece, peaks))
    return [(start + lo, start + hi) for lo, hi in runs if hi - lo >= defect_levels.CLIP_MIN_RUN]


def missing_overshoot(samples, runs):
    """The waveform of the overshoot still missing on `runs`: zeros elsewhere."""
    missing = np.zeros(len(samples), dtype=np.float64)
    for lo, hi in runs:
        missing[lo:hi] = _run_overshoot(samples, lo, hi)
    return missing


def _runs(mask):
    """`(lo, hi)` of each True run in `mask`."""
    padded = np.concatenate(([False], np.asarray(mask, dtype=bool), [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[0::2], edges[1::2]))


def _run_overshoot(samples, lo, hi):
    """The missing crest of one run: a parabola from the edges' slope, never under the plateau."""
    level = float(np.mean(np.abs(samples[lo:hi])))
    slope = _edge_slope(samples, lo, hi)
    overshoot = slope * (hi - lo) / 4.0
    if overshoot <= 0.0 or level <= POWER_FLOOR:
        return np.zeros(hi - lo)
    ramp = np.linspace(-1.0, 1.0, hi - lo)
    crest = overshoot * (1.0 - ramp * ramp)
    return np.sign(samples[lo:hi] + POWER_FLOOR) * crest


def _edge_slope(samples, lo, hi):
    """The steeper absolute slope at the run's two edges."""
    left = abs(samples[lo] - samples[lo - 1]) if lo > 0 else 0.0
    right = abs(samples[hi - 1] - samples[hi]) if hi < len(samples) else 0.0
    return max(left, right)


def _nmr_db(samples, missing, event, rate, offset_db):
    """The largest NMR of `missing` against the programme around `event`."""
    start, stop = int(event["start"]), int(event["end"])
    half = auditory.NMR_FRAME
    low, high = max(0, start - half), min(len(samples), stop + half)
    reference = samples[low:high] - missing[low:high]
    return float(np.max(auditory.band_nmr(reference, missing[low:high], rate, offset_db)))
