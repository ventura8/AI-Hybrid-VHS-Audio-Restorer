"""Escalating repair attempts for one mapped event (`modules/verified_repair.py`).

A still-audible event is retried with a wider span, a lower local threshold, then LSAR,
gap-wise Burg, and a similarity copy from the same tape. Each attempt writes only its span
plus fade; the caller keeps the attempt with the lowest audible residual.
"""

import functools

import numpy as np

from modules import event_repair, gap_similarity, verified_guard, verified_hum

WIDEN_SAMPLES = (0, 8, 32, 64)
CRACKLE_THRESHOLDS = (None, 5.0, 4.0)
CLIP_SHARES = (None, 0.99, 0.98)
COPY_MIN_SCORE = 0.35


def attempts(audio, event, rate):
    """Each candidate repair of `event` on a copy of `audio`, in escalation order."""
    kind = event.get("type")
    builders = {
        "click": _gap_attempts,
        "dropout": _gap_attempts,
        "crackle": _crackle_attempts,
        "clip": _clip_attempts,
        "hum": _hum_attempts,
    }
    builder = builders.get(kind)
    return [] if builder is None else builder(audio, event, rate)


def _gap_attempts(audio, event, rate):
    """The event repair's own fill, then LSAR, Burg and a similarity copy, each widening."""
    found = []
    for widen in WIDEN_SAMPLES:
        spanned = _widened(event, audio, widen)
        found.append(_filled(audio, spanned, rate))
        found.append(_lsar(audio, spanned, rate))
        found.append(_burg(audio, spanned, rate))
        found.append(_copy(audio, spanned, rate))
    return [item for item in found if item is not None]


def _crackle_attempts(audio, event, rate):
    """Declick at the mapped threshold, then lower local thresholds, then a wider span."""
    found = []
    for threshold in CRACKLE_THRESHOLDS:
        found.append(_declick(audio, event, rate, threshold))
        found.append(_declick_passes(audio, event, rate, threshold, 3))
    found.append(_declick_passes(audio, _widened(event, audio, 32), rate, 4.0, 3))
    return [item for item in found if item is not None]


def _clip_attempts(audio, event, rate):
    """Declip at the mapped plateau, then a lower share, then a wider span."""
    found = [_declip(audio, event, rate, share) for share in CLIP_SHARES]
    found.append(_declip(audio, _widened(event, audio, 8), rate, 0.98))
    return [item for item in found if item is not None]


def _hum_attempts(audio, event, rate):
    """Tracked subtraction on the mapped span, then on a span widened by the fade."""
    first = verified_hum.repair_span(audio, event, rate)
    wider = verified_hum.repair_span(audio, _widened_time(event, audio, rate, verified_guard.FADE_S), rate)
    return [item for item in (first, wider) if item is not audio]


def _filled(audio, event, rate):
    """The event repair's own gap fill (LSAR, Burg or long-gap LSAR by length)."""
    return _fill_channels(audio, event, rate, _fill_window)


def _lsar(audio, event, rate):
    """One LSAR fill of a click or dropout."""
    return _fill_channels(audio, event, rate, _lsar_window)


def _burg(audio, event, rate):
    """One gap-wise Burg fill of a click or dropout."""
    return _fill_channels(audio, event, rate, _burg_window)


def _copy(audio, event, rate):
    """A similarity copy over the gap, when a match clears the verified score."""
    out = np.array(audio, dtype=np.float32, copy=True)
    start, stop = int(event["start"]), int(event["end"])
    margin = int(round(gap_similarity.SIMILARITY_CONTEXT_S * rate))
    changed = False
    for channel in _channels(event, out.shape[1]):
        if _copy_channel(out, channel, start, stop, margin, rate):
            changed = True
    return out if changed else None


def _copy_channel(out, channel, start, stop, margin, rate):
    """Copy a match into `out[start:stop, channel]`; True when the channel changed."""
    low, high = max(0, start - margin), min(len(out), stop + margin)
    window = np.array(out[low:high, channel], dtype=np.float64, copy=True)
    if not _copy_window(window, start - low, stop - low, rate):
        return False
    gap = slice(start - low, stop - low)
    out[start:stop, channel] = window[gap].astype(np.float32)
    return True


def _declick(audio, event, rate, threshold):
    """Declick inside a crackle span, optionally at a lower threshold."""
    kernel = functools.partial(_declick_window, threshold=threshold)
    return _fill_channels(audio, event, rate, kernel)


def _declick_passes(audio, event, rate, threshold, passes):
    """`passes` declick rounds, each on the last one's output."""
    current = np.array(audio, dtype=np.float32, copy=True)
    changed = False
    for _ in range(passes):
        nxt = _declick(current, event, rate, threshold)
        if nxt is None:
            break
        current, changed = nxt, True
    return current if changed else None


def _declip(audio, event, rate, share):
    """Declip the event's runs, optionally at a lower plateau share."""
    kernel = functools.partial(_declip_window, share=share)
    return _fill_channels(audio, event, rate, kernel)


def _fill_channels(audio, event, rate, kernel):
    """`kernel` applied on each of `event`'s channels; None when nothing changed."""
    out = np.array(audio, dtype=np.float32, copy=True)
    start, stop = int(event["start"]), int(event["end"])
    if stop <= start:
        return None
    changed = False
    for channel in _channels(event, out.shape[1]):
        window, low = _window(out[:, channel], event, rate)
        if kernel(window, start - low, stop - low, event_repair.severity_of(event), rate):
            gap = slice(start - low, stop - low)
            out[start:stop, channel] = window[gap].astype(np.float32)
            changed = True
    return out if changed else None


def _window(channel, event, rate):
    """A context window around `event` on one channel, and its first sample."""
    start, stop = int(event["start"]), int(event["end"])
    low, high = event_repair.context_bounds(event, (start, stop), rate, len(channel))
    return np.array(channel[low:high], dtype=np.float64, copy=True), low


def _fill_window(window, start, stop, severity, rate):
    """The event repair's length-dependent fill of the window's gap."""
    return event_repair.fill_gap(window, start, stop, severity, rate)


def _lsar_window(window, start, stop, severity, rate):
    """LSAR on the window's gap."""
    return event_repair.interpolate(window, start, stop, event_repair.gap_order(severity, stop - start, rate))


def _burg_window(window, start, stop, severity, _rate):
    """Gap-wise Burg on the window's gap."""
    return event_repair.burg_janssen(window, start, stop, severity)


def _copy_window(window, start, stop, rate):
    """Similarity copy on the window's gap, independent of `two_pass_gap_similarity`."""
    best = _best_copy(window, start, stop, rate)
    return gap_similarity.copy_from(window, start, stop, rate, best, None)


def _best_copy(window, start, stop, rate):
    """The best candidate start at `COPY_MIN_SCORE`, or None."""
    neighbour = max(1, int(round(gap_similarity.NEIGHBOUR_S * rate)))
    starts, score = gap_similarity.scores(window, start, stop, neighbour, ())
    if score.size == 0:
        return None
    pick = int(np.argmax(score))
    if not np.isfinite(score[pick]) or float(score[pick]) < COPY_MIN_SCORE:
        return None
    return int(starts[pick])


def _declick_window(window, start, stop, severity, rate, threshold):
    """Declick with an optional override of the local threshold."""
    return event_repair.declick(window, start, stop, severity, rate, threshold)


def _declip_window(window, start, stop, severity, rate, share):
    """Declip with an optional override of the plateau share."""
    return event_repair.declip(window, start, stop, severity, rate, share)


def _channels(event, count):
    """The channels `event` covers."""
    channel = event.get("channel")
    if channel is None:
        return range(count)
    return [channel] if isinstance(channel, int) and not isinstance(channel, bool) and 0 <= channel < count else []


def _widened(event, audio, samples):
    """`event` with `samples` more either side, clamped to the file."""
    if samples <= 0:
        return event
    start = max(0, int(event["start"]) - samples)
    stop = min(len(audio), int(event["end"]) + samples)
    return {**event, "start": start, "end": stop}


def _widened_time(event, audio, rate, seconds):
    """`event` widened by `seconds` either side."""
    return _widened(event, audio, int(round(seconds * rate)))
