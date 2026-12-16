"""AR continuation from reliable gap edges, with bounded reads and persistent filter state for long mutes."""

import numpy as np
import scipy.signal

from . import defect_impulses
from .event_repair_lsar import _coefficients

BLOCK_SAMPLES = 32768
HISTORY_SAMPLES = 4096


class Continuation:
    """The free response and the residual-driven response of one edge's model, in prediction order."""

    def __init__(self, past, coefficients, skip):
        order = len(coefficients) - 1
        self.coefficients = coefficients
        self.sigma = float(np.std(scipy.signal.lfilter(coefficients, [1.0], past)[order:]))
        self.free = scipy.signal.lfiltic([1.0], coefficients, y=past[::-1][:order])
        self.noise = np.zeros(order)
        if skip:
            # Advance across pending damage without consuming any of the gap's shared random draw.
            _, self.free = scipy.signal.lfilter([1.0], coefficients, np.zeros(skip), zi=self.free)

    def take(self, count, rng):
        """Continue both filters without resetting either at a block boundary."""
        coherent, self.free = scipy.signal.lfilter([1.0], self.coefficients, np.zeros(count), zi=self.free)
        excitation = rng.standard_normal(count) * self.sigma
        noise, self.noise = scipy.signal.lfilter([1.0], self.coefficients, excitation, zi=self.noise)
        return coherent, noise


def fit(past, excluded, order):
    """Fit the nearest usable run, allowing four clean samples per coefficient with or without a mask."""
    runs = [(0, len(past))] if excluded is None else defect_impulses.true_runs(~excluded)
    for lo, hi in reversed(runs):
        fitted = max(1, min(order, (hi - lo) // 4))
        coefficients = _coefficients(past[lo:hi], fitted)
        if coefficients is not None:
            return Continuation(past[lo:hi], coefficients, len(past) - hi)
    return None


def _edge(bounds, channel, order, source, reverse):
    """Read only the outside history, oriented towards the gap."""
    fetch, pending = source
    if bounds[0] == bounds[1]:
        return None
    past = fetch(*bounds)[:, channel].astype(np.float64)
    excluded = pending(bounds, channel)
    if reverse:
        past = past[::-1]
        excluded = None if excluded is None else excluded[::-1]
    return fit(past, excluded, order)


def stream(span, order, channels, frames, access, pending):
    """Fill each channel from its true edges. Keep one model per side and count each changed channel once."""
    start, stop = span
    source = access[0], pending
    changed = 0
    for channel in channels:
        left = _edge((max(0, start - HISTORY_SAMPLES), start), channel, order, source, False)
        right = _edge((stop, min(frames, stop + HISTORY_SAMPLES)), channel, order, source, True)
        if left is not None or right is not None:
            _write(span, channel, (left, right), access)
            changed += 1
    return changed


def _write(span, channel, models, access):
    """Write the forward contribution first, then add the backward one in reverse block order."""
    start, stop = span
    fetch, store = access
    for direction, model in enumerate(models):
        if model is None:
            continue
        rng = np.random.default_rng((start + stop, direction))
        for offset in range(0, stop - start, BLOCK_SAMPLES):
            size = min(BLOCK_SAMPLES, stop - start - offset)
            first = stop - offset - size if direction else start + offset
            rows = fetch(first, first + size).copy()
            parts = model.take(size, rng)
            _mix(rows[:, channel], parts, (offset, stop - start), direction, models[1 - direction] is not None)
            store(first, rows)


def _mix(target, parts, position, reverse, paired):
    """Use one linear programme fade and equal-power noise fade across the entire gap, including short end blocks."""
    coherent, noise = parts
    offset, count = position
    if reverse:
        target = target[::-1]
    if not paired:
        target[:] = coherent + noise
        return
    ramp = (offset + np.arange(len(target)) + 0.5) / count
    contribution = coherent * (1.0 - ramp) + noise * np.cos(0.5 * np.pi * ramp)
    if reverse:
        target += contribution
    else:
        target[:] = contribution
