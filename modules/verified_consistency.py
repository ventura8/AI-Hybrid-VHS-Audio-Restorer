"""Consistency of one verified-repair attempt: edge continuity and a fill's match to its AR prediction.

Audibility alone can keep the first fill that clears the ear, even when a later fill sits closer
to the programme the gap interrupted. Among attempts with the same residual the repair keeps the
one whose span continues its edges and, for a click or a clip, the one nearest the LSAR
prediction from the neighbours. A dropout fill is held to its neighbours' energy. A clip
rebuild whose crest overshoots that prediction is refused.
"""

import numpy as np

from modules import event_repair

POWER_FLOOR = 1e-20
# Below this AR mismatch a mapped click is programme the detector over-called: true injected
# clicks on realistic-v2 sit above 0.10; clean-programme false clicks sit near 0.0005.
CLICK_AR_FLOOR = 0.02
# On a quiet programme the floor follows the level around the click, so an audible click there is still repaired.
CLICK_AR_SHARE = 0.2
CLICK_CONTEXT_S = 0.05


def cost(audio, event, rate):
    """Lower is more consistent with the span's edges and, for a gap, with its AR prediction."""
    start, stop = int(event["start"]), int(event["end"])
    edge = _edge_jump(audio, start, stop)
    kind = event.get("type")
    if kind in ("click", "clip", "crackle"):
        return edge + _ar_mismatch(audio, event, rate)
    if kind == "dropout":
        return edge + _energy_mismatch(audio, start, stop)
    return edge


def repair_ok(before, after, event, rate):
    """True when the repair is no less consistent than the original span.

    A false click on clean programme already matches its AR neighbours (below
    `_click_floor`) and is refused even when a fade slightly lowers the edge cost. A
    true impulse's fill lowers the AR cost.
    """
    if event.get("type") == "click" and _ar_mismatch(before, event, rate) < _click_floor(before, event, rate):
        return False
    return cost(after, event, rate) <= cost(before, event, rate) + 1e-6


def _click_floor(audio, event, rate):
    """The AR mismatch under which a click is programme: `CLICK_AR_FLOOR`, lower where the programme is quiet."""
    start, stop, pad = int(event["start"]), int(event["end"]), max(1, int(CLICK_CONTEXT_S * rate))
    low, high = max(0, start - pad), stop + pad
    around = np.concatenate([_mono(audio[low:start]), _mono(audio[stop:high])])
    level = float(np.sqrt(np.mean(around**2))) if len(around) else 0.0
    return min(CLICK_AR_FLOOR, CLICK_AR_SHARE * level)


def clip_ok(before, after, event, rate):
    """True when a clip rebuild is no less consistent than the original span."""
    return repair_ok(before, after, event, rate)


def _edge_jump(audio, start, stop):
    """Mean absolute sample step at the span's two edges, over every channel."""
    values = np.asarray(audio, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    jumps = []
    if start > 0:
        jumps.append(float(np.mean(np.abs(values[start] - values[start - 1]))))
    if stop < len(values):
        jumps.append(float(np.mean(np.abs(values[stop - 1] - values[stop]))))
    return float(np.mean(jumps)) if jumps else 0.0


def _energy_mismatch(audio, start, stop):
    """How far the span's RMS sits from its immediate neighbours, as a ratio distance."""
    mono = _mono(audio)
    if stop <= start:
        return 0.0
    found = float(np.sqrt(np.mean(mono[start:stop] ** 2)))
    width = max(1, stop - start)
    left = mono[slice(max(0, start - width), start)]
    right = mono[slice(stop, min(len(mono), stop + width))]
    parts = [part for part in (left, right) if len(part)]
    target = float(np.sqrt(np.mean(np.concatenate(parts) ** 2))) if parts else found
    return abs(found - target) / max(target, POWER_FLOOR)


def _ar_mismatch(audio, event, rate):
    """RMS of the filled span against an LSAR prediction from its neighbours.

    The fit is cropped to a local neighbourhood so a repair elsewhere in a shared
    verified-repair window cannot change this cost and let a false click through.
    """
    start, stop = int(event["start"]), int(event["end"])
    if stop <= start:
        return 0.0
    prediction = event.get("_prediction")
    if "_prediction" not in event:
        prediction = _predict(audio, event, rate)
    if prediction is None:
        return 0.0
    err = _mono(audio[start:stop]) - prediction
    return float(np.sqrt(np.mean(err**2)))


def with_prediction(audio, event, rate):
    """Reuse the crackle prediction across joins. Only samples outside the gap enter the first fit."""
    if event["type"] != "crackle":
        return event
    return {**event, "_prediction": _predict(audio, event, rate)}


def _predict(audio, event, rate):
    start, stop = int(event["start"]), int(event["end"])
    order = event_repair.gap_order(event_repair.severity_of(event), stop - start, rate)
    mono, local_start, local_stop = _local_mono(audio, start, stop, order)
    predicted = np.array(mono, dtype=np.float64, copy=True)
    if not event_repair.interpolate(predicted, local_start, local_stop, order):
        return None
    return predicted[local_start:local_stop]


def _local_mono(audio, start, stop, order):
    """Mono crop around `[start, stop)` with `order` of context, and the span inside that crop."""
    pad = max(order * 4, 64)
    low = max(0, start - pad)
    high = min(len(audio), stop + pad)
    return _mono(audio[low:high]), start - low, stop - low


def _mono(audio):
    """A 1-D view of `audio`."""
    values = np.asarray(audio, dtype=np.float64)
    return values.mean(axis=1) if values.ndim == 2 else values
