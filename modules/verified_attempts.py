"""Escalating repair attempts for one mapped event (`modules/verified_repair.py`).

A still-audible event is retried with a wider span, a lower local threshold, then LSAR,
gap-wise Burg, and a similarity copy from the same tape. Each attempt writes only its span
plus fade; the caller keeps the attempt with the lowest audible residual.
"""

import functools

import numpy as np

from modules import defect_impulses, event_repair, gap_similarity, verified_consistency, verified_hum

WIDEN_SAMPLES = (0, 8, 32, 64)
CRACKLE_THRESHOLDS = (None, 5.0, 4.0, 3.0, 1.5)
CLIP_SHARES = (None, 0.99, 0.98)
COPY_MIN_SCORE = 0.35
LEVEL_HOLE_DB = 3.0
CREST_MARGIN = 1.25


def attempts(audio, event, rate, copy_fill=None):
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
    if builder is None:
        return []
    found = builder(audio, event, rate)
    planned = _planned_copy(audio, event, copy_fill, rate)
    return found if planned is None else found + [planned]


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


def _planned_copy(audio, event, copy_fill, rate):
    """`audio` with a precomputed whole-tape copy written on the gap, or None."""
    if copy_fill is None:
        return None
    start, stop = int(event["start"]), int(event["end"])
    if copy_fill.shape[0] != stop - start:
        return None
    out = np.array(audio, dtype=np.float32, copy=True)
    out[start:stop] = np.asarray(copy_fill, dtype=np.float32)
    for channel in range(out.shape[1]):
        window = np.array(out[:, channel], dtype=np.float64, copy=True)
        _level_gap(window, start, stop, "dropout", rate)
        out[:, channel] = window.astype(np.float32)
    return out


def _crackle_attempts(audio, event, rate):
    """Declick at the mapped threshold, then lower local thresholds, then a wider span."""
    found = _declick_ladder(audio, event, rate)
    found.extend(_leftover_fills(found, event, rate))
    found.extend(_declick(item, event, rate, 1.5) for item in list(found) if item is not None)
    found.append(_declick_passes(audio, event, rate, 1.0, 8))
    return [item for item in found if item is not None]


def _declick_ladder(audio, event, rate):
    """Declick attempts from the mapped threshold down to 1.5, plus two widened spans."""
    found = []
    for threshold in CRACKLE_THRESHOLDS:
        found.append(_declick(audio, event, rate, threshold))
        found.append(_declick_passes(audio, event, rate, threshold, 3))
    found.append(_declick_passes(audio, _widened(event, audio, 32), rate, 4.0, 3))
    found.append(_declick_passes(audio, _widened(event, audio, 32), rate, 3.0, 5))
    found.append(_declick_passes(audio, event, rate, 1.5, 8))
    return found


def _leftover_fills(found, event, rate):
    """Leftover-click fills of each declick attempt that changed the span."""
    return [_leftover_after(None, item, event, rate) for item in found if item is not None]


def predict_crest(audio, event, rate):
    """Constrain the local fit at the ceiling, allowing near-peak shoulders to follow the prediction."""
    trial = audio.copy()
    region = slice(event["start"], event["end"])
    for channel in _channels(event, audio.shape[1]):
        prediction = verified_consistency._predict(audio[:, channel], event, rate)
        if prediction is not None:
            _project_crest(trial[region, channel], prediction)
    return trial


def _project_crest(values, prediction):
    """Only samples at the actual extreme are known to have saturated."""
    direction = np.sign(values)
    saturated = np.abs(values) == np.max(np.abs(values))
    # The converter lost the overshoot, not its sign. Preserve this lower
    # bound even when the predicted crest falls back inside the flat top.
    projected = direction * np.maximum(np.abs(values), direction * prediction)
    values[1:-1] = projected[1:-1]
    # The detector includes near-ceiling shoulders. Let those endpoints move
    # in either direction, but retain a saturated endpoint to anchor the join.
    for edge in (0, -1):
        if not saturated[edge]:
            values[edge] = prediction[edge]


def _clip_attempts(audio, event, rate):
    """Declip at the mapped plateau, then a lower share, then a wider span."""
    found = [_declip(audio, event, rate, share) for share in CLIP_SHARES]
    found.append(_declip(audio, _widened(event, audio, 8), rate, 0.98))
    found.append(_hermite_clip(audio, event, rate))
    return [item for item in found if item is not None]


def _hum_attempts(audio, event, rate):
    """Tracked subtraction on the mapped span, ramped at that span's own edges."""
    first = verified_hum.repair_span(audio, event, rate)
    second = verified_hum.repair_span_global(audio, event, rate)
    return [item for item in (first, second) if item is not audio]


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
    _level_gap(window, start - low, stop - low, "dropout", rate)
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
        if _fill_one_channel(out, channel, event, rate, kernel):
            changed = True
    return out if changed else None


def _fill_one_channel(out, channel, event, rate, kernel):
    """Apply `kernel` on one channel of `event`; True when that channel changed."""
    start, stop = int(event["start"]), int(event["end"])
    window, low = _window(out[:, channel], event, rate)
    if not kernel(window, start - low, stop - low, event_repair.severity_of(event), rate):
        return False
    kind = "dropout" if event.get("type") == "dropout" else None
    _level_gap(window, start - low, stop - low, kind, rate)
    out[start:stop, channel] = window[slice(start - low, stop - low)].astype(np.float32)
    return True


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
    """Declip with an optional override of the plateau share, then cap an overshot crest."""
    edges = np.array(window, dtype=np.float64, copy=True)
    levels = event_repair.clip_levels(window[start:stop])
    changed = event_repair.declip(window, start, stop, severity, rate, share)
    if changed:
        _cap_crest(window, start, stop, levels, edges)
    return changed


def _level_gap(window, start, stop, kind, rate):
    """Scale a quiet click or dropout fill up to the quieter neighbour the hole guard reads."""
    if not _level_ready(window, start, stop, kind, rate):
        return
    target = _quiet_neighbour_rms(window, start, stop, rate)
    found = _rms(window[start:stop])
    if _under_db(target, found) > LEVEL_HOLE_DB:
        window[start:stop] *= target / found


def _level_ready(window, start, stop, kind, rate):
    """Whether a gap fill can be scaled to its neighbours."""
    if kind not in ("click", "dropout") or stop <= start:
        return False
    return _quiet_neighbour_rms(window, start, stop, rate) > 0.0 and _rms(window[start:stop]) > 0.0


def _quiet_neighbour_rms(window, start, stop, rate):
    """RMS of the quieter immediate side the hole guard uses."""
    margin = max(stop - start, 1)
    left = window[slice(max(0, start - margin), start)]
    right = window[slice(stop, min(len(window), stop + margin))]
    parts = [_rms(part) for part in (left, right) if len(part)]
    return min(parts) if parts else 0.0


def _rms(samples):
    """Root mean square of `samples`."""
    values = np.asarray(samples, dtype=np.float64)
    return float(np.sqrt(np.mean(values**2))) if len(values) else 0.0


def _under_db(reference, found):
    """How far `found` sits under `reference`, in dB."""
    return float(10.0 * np.log10(max(reference, 1e-20) ** 2 / max(found, 1e-20) ** 2))


def _cap_crest(window, start, stop, levels, edges):
    """Hold rebuilt clip samples to the parabola the original edges' slope allows, at least the clip level."""
    limit = _crest_limit(edges, start, stop, levels)
    window[start:stop] = np.clip(window[start:stop], -max(limit[1], levels[1]), max(limit[0], levels[0]))


def _crest_limit(window, start, stop, levels):
    """`(positive, negative)` ceilings from the clip level and the edge-slope parabola."""
    slope = _edge_slope(window, start, stop)
    overshoot = CREST_MARGIN * slope * max(1, stop - start) / 4.0
    return levels[0] + overshoot, levels[1] + overshoot


def _edge_slope(window, start, stop):
    """The steeper absolute slope at the span's two edges."""
    left = abs(window[start] - window[start - 1]) if start > 0 else 0.0
    right = abs(window[stop - 1] - window[stop]) if stop < len(window) else 0.0
    return max(left, right)


def _hermite_clip(audio, event, rate):
    """A cubic Hermite rebuild of each clipped run, held at or beyond the clip level."""
    return _fill_channels(audio, event, rate, _hermite_window)


def _hermite_window(window, start, stop, _severity, _rate):
    """Hermite continuation of the clipped samples in `[start, stop)`; True when any moved."""
    edges = np.array(window, dtype=np.float64, copy=True)
    levels = event_repair.clip_levels(window[start:stop])
    clipped = event_repair.at_ceiling(window[start:stop], levels)
    if not clipped.any():
        return False
    rebuilt = _hermite_span(window, start, stop)
    ceiling = np.where(window[start:stop] > 0.0, levels[0], levels[1])
    held = np.sign(window[start:stop]) * np.maximum(np.abs(rebuilt), ceiling)
    window[start:stop] = np.where(clipped, held, window[start:stop])
    _cap_crest(window, start, stop, levels, edges)
    return True


def _hermite_span(window, start, stop):
    """Cubic Hermite samples for `[start, stop)` from the edges and their slopes."""
    count = max(1, stop - start)
    left = window[start - 1] if start > 0 else window[start]
    right = window[stop] if stop < len(window) else window[stop - 1]
    slope_l = left - window[start - 2] if start > 1 else 0.0
    slope_r = (window[stop + 1] - right) if stop + 1 < len(window) else 0.0
    phase = (np.arange(count) + 1.0) / (count + 1.0)
    h00 = 2.0 * phase**3 - 3.0 * phase**2 + 1.0
    h10 = phase**3 - 2.0 * phase**2 + phase
    h01 = -2.0 * phase**3 + 3.0 * phase**2
    h11 = phase**3 - phase**2
    return h00 * left + h10 * slope_l * count + h01 * right + h11 * slope_r * count


def _leftover_after(_audio, repaired, event, rate):
    """`repaired` with leftover audible clicks filled, or None when nothing changed."""
    return _fill_leftover_clicks(repaired, event, rate)


def _fill_leftover_clicks(audio, event, rate):
    """Declick each leftover click still inside a crackle span."""
    out = np.array(audio, dtype=np.float32, copy=True)
    changed = _fill_all_channels(out, event, rate)
    if changed:
        _fill_all_channels(out, event, rate)
    return out if changed else None


def _fill_all_channels(out, event, rate):
    """Fill leftover clicks on every channel of `event`; True when any channel changed."""
    start, stop = int(event["start"]), int(event["end"])
    changed = False
    for channel in _channels(event, out.shape[1]):
        if _fill_channel_clicks(out, channel, start, stop, rate):
            changed = True
    return changed


def _fill_channel_clicks(out, channel, start, stop, rate):
    """Fill every click `click_events` still finds on `[start, stop)` of `channel`."""
    clicks = defect_impulses.click_events(np.asarray(out[:, channel], dtype=np.float64), rate, 0, (start, stop), channel)
    changed = False
    for click in clicks:
        if _fill_one_click(out, channel, click, rate):
            changed = True
    return changed


def _fill_one_click(out, channel, click, rate):
    """Declick one leftover click on `channel` with a short guard; True when the span changed."""
    lo = max(0, int(click["start"]) - 8)
    hi = min(len(out), int(click["end"]) + 8)
    if hi <= lo:
        return False
    window, low = _window(out[:, channel], {"type": "click", "start": lo, "end": hi}, rate)
    if not event_repair.declick(window, lo - low, hi - low, 0.5, rate, 1.5):
        return False
    out[lo:hi, channel] = window[slice(lo - low, hi - low)].astype(np.float32)
    return True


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
