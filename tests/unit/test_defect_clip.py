"""Audible clipping residual: remaining flat-top missing overshoot against the masked threshold."""

import numpy as np

from modules.ear import defect_clip

RATE = 8000


def _clipped(seconds=1.0, ceiling=0.55):
    time = np.arange(int(seconds * RATE)) / RATE
    clean = 0.9 * np.sin(2.0 * np.pi * 80.0 * time)
    clipped = np.clip(clean, -ceiling, ceiling)
    return clean, clipped


def _event(signal, ceiling=0.55):
    mask = np.abs(signal) >= 0.998 * ceiling
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    runs = list(zip(edges[0::2], edges[1::2]))
    start, stop = max(runs, key=lambda run: run[1] - run[0])
    return {"type": "clip", "start": int(start), "end": int(stop), "channel": None, "severity": 1.0, "meta": {}}


def test_a_remaining_flat_top_reads_audible_missing_overshoot():
    _clean, clipped = _clipped()
    event = _event(clipped)
    assert defect_clip.remaining_runs(clipped, event)
    assert defect_clip.clip_excess(clipped, event, RATE, 80.0) > 0.0


def test_a_restored_crest_reads_no_clip_residual():
    clean, clipped = _clipped()
    event = _event(clipped)
    assert defect_clip.clip_excess(clean, event, RATE, 80.0) == 0.0


def test_missing_overshoot_is_zero_outside_the_runs():
    _clean, clipped = _clipped()
    event = _event(clipped)
    runs = defect_clip.remaining_runs(clipped, event)
    missing = defect_clip.missing_overshoot(clipped, runs)
    mask = np.ones(len(clipped), dtype=bool)
    for lo, hi in runs:
        mask[lo:hi] = False
    assert not np.any(missing[mask])
    assert np.any(missing[~mask])
