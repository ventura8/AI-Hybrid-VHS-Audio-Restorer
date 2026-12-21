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


def cost(audio, event, rate):
    """Lower is more consistent with the span's edges and, for a gap, with its AR prediction."""
    start, stop = int(event["start"]), int(event["end"])
    edge = _edge_jump(audio, start, stop)
    kind = event.get("type")
    if kind in ("click", "clip"):
        return edge + _ar_mismatch(audio, event, rate)
    if kind == "dropout":
        return edge + _energy_mismatch(audio, start, stop)
    return edge


def clip_ok(before, after, event, rate):
    """True when a clip rebuild is no less consistent than the original span."""
    return cost(after, event, rate) <= cost(before, event, rate) + 1e-6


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
    """RMS of the filled span against an LSAR prediction from its neighbours."""
    start, stop = int(event["start"]), int(event["end"])
    mono = _mono(audio)
    predicted = np.array(mono, dtype=np.float64, copy=True)
    order = event_repair.gap_order(event_repair.severity_of(event), stop - start, rate)
    if stop <= start or not event_repair.interpolate(predicted, start, stop, order):
        return 0.0
    err = mono[start:stop] - predicted[start:stop]
    return float(np.sqrt(np.mean(err**2))) if len(err) else 0.0


def _mono(audio):
    """A 1-D view of `audio`."""
    values = np.asarray(audio, dtype=np.float64)
    return values.mean(axis=1) if values.ndim == 2 else values
