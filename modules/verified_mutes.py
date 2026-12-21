"""Recover digital mutes absent from a shared pass-one map during verified repair."""

import numpy as np

from modules import defect_levels, verified_window
from modules.defect_impulses import make_event, true_runs


def missing(audio, rate, events):
    """Propose only exact all-channel silence bracketed by live programme."""
    mapped = verified_window.SpanIndex()
    for event in events:
        if event["type"] == "dropout":
            mapped.add(event["start"], event["end"], True)
    return [_event(start, stop, floor) for start, stop, floor in _gaps(audio, rate) if not any(mapped.hits(start, stop))]


def _event(start, stop, floor):
    depth = floor - defect_levels.LEVEL_FLOOR_DBFS
    return make_event("dropout", start, stop, None, depth, {"floor_db": floor})


def _gaps(audio, rate):
    """Own each run by its first sample, with lookahead for a complete right edge."""
    minimum = max(1, round(rate * defect_levels.DROPOUT_FRAME_S))
    maximum = rate // 4
    for base in range(0, len(audio), rate):
        for start, stop in _runs(audio, base, rate, maximum):
            if minimum <= stop - start <= maximum:
                floor = _shoulders(audio, start, stop, rate)
                if floor > defect_levels.MUTE_DBFS + defect_levels.DROPOUT_DEPTH_DB:
                    yield start, stop, floor


def _runs(audio, base, rate, maximum):
    low = max(0, base - 1)
    block = audio[slice(low, base + rate + maximum)]
    for left, right in true_runs(np.all(block == 0, axis=1)):
        if base <= low + left < base + rate and left and right < len(block):
            yield low + left, low + right


def _shoulders(audio, start, stop, rate):
    """Use the quieter flank so a transition into digital silence cannot supply both sides."""
    width = max(1, round(rate * defect_levels.DROPOUT_COARSE_S))
    left = audio[slice(max(0, start - width), start)]
    right = audio[slice(stop, stop + width)]
    power = min(np.mean(side.astype(np.float64) ** 2) for side in (left, right))
    return float(10 * np.log10(power + 1e-30))
