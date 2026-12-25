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
        # Advance across pending damage without a skip-sized array or any of the gap's shared random draw.
        for offset in range(0, skip, BLOCK_SAMPLES):
            size = min(BLOCK_SAMPLES, skip - offset)
            _, self.free = scipy.signal.lfilter([1.0], coefficients, np.zeros(size), zi=self.free)

    def can_continue(self):
        """A nonzero history can still leave both responses silent after the model advances past damage."""
        return self.sigma > 0.0 or np.any(self.free)

    def take(self, count, rng):
        """Continue both filters without resetting either at a block boundary."""
        coherent, self.free = scipy.signal.lfilter([1.0], self.coefficients, np.zeros(count), zi=self.free)
        excitation = rng.standard_normal(count) * self.sigma
        noise, self.noise = scipy.signal.lfilter([1.0], self.coefficients, excitation, zi=self.noise)
        return coherent, noise


def fit(past, excluded, order, skip=0):
    """Fit the nearest usable run, allowing four clean samples per coefficient with or without a mask."""
    runs = [(0, len(past))] if excluded is None else defect_impulses.true_runs(~excluded)
    for lo, hi in reversed(runs):
        fitted = max(1, min(order, (hi - lo) // 4))
        coefficients = _coefficients(past[lo:hi], fitted)
        if coefficients is not None:
            model = Continuation(past[lo:hi], coefficients, skip + len(past) - hi)
            if model.can_continue():
                return model
    return None


def window_models(window, span, order, exclude, history):
    """Keep local predictions when either side fits. Otherwise search the recording with its full damage map."""
    start, stop = span
    left = right = None
    if exclude is not None:
        mask = np.asarray(exclude, dtype=bool)
        left, right = mask[:start], mask[stop:][::-1]
    models = fit(window[:start], left, order), fit(window[stop:][::-1], right, order)
    if not any(models) and history is not None:
        return history(order)
    return models


def _bounds(edge, near, far):
    """Absolute sample bounds for two distances measured outwards from a gap edge towards a file edge."""
    origin, end = edge
    return (origin + near, origin + far) if end > origin else (origin - far, origin - near)


def _damage(edge, channel, pending, offset, end):
    """Pending runs in one history block, nearest first, as distances from the gap."""
    mask = pending(_bounds(edge, offset, end), channel)
    if mask is None:
        return
    outward = mask if edge[1] > edge[0] else mask[::-1]
    for lo, hi in defect_impulses.true_runs(outward):
        yield offset + lo, offset + hi


def _clean_blocks(start, stop):
    """A run ending at damage or the file edge can include a partial block carried from the previous mask."""
    for near in range(start, stop, HISTORY_SAMPLES):
        yield near, min(stop, near + HISTORY_SAMPLES)


def _histories(edge, channel, pending):
    """Find contiguous clean runs across mask blocks. Carry only the start distance across a block boundary."""
    length = abs(edge[1] - edge[0])
    start = 0
    for offset in range(0, length, HISTORY_SAMPLES):
        end = min(offset + HISTORY_SAMPLES, length)
        for lo, hi in _damage(edge, channel, pending, offset, end):
            yield from _clean_blocks(start, lo)
            start = hi
        if end - start >= HISTORY_SAMPLES:
            yield start, start + HISTORY_SAMPLES
            start += HISTORY_SAMPLES
    yield from _clean_blocks(start, length)


def _edge(edge, channel, order, source):
    """Search outwards, fitting at most one history block at a time in prediction order."""
    fetch, pending = source
    for near, far in _histories(edge, channel, pending):
        if far - near < 4:
            continue
        past = fetch(*_bounds(edge, near, far))[:, channel].astype(np.float64)
        model = fit(past[::-1] if edge[1] > edge[0] else past, None, order, near)
        if model is not None:
            return model
    return None


def edge_models(span, frames, source, channel, order):
    """Fit from the recording's true edges when a local window is insufficient or the gap must be streamed."""
    start, stop = span
    return _edge((start, 0), channel, order, source), _edge((stop, frames), channel, order, source)


def stream(span, order, channels, frames, access, pending):
    """Fill each channel from its true edges. Keep one model per side and count each changed channel once."""
    source = access[0], pending
    changed = 0
    for channel in channels:
        left, right = edge_models(span, frames, source, channel, order)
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
