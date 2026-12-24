"""Settle new audible clicks a verified repair left at a mapped span's edge.

A click fill can unmask a programme transient just past the span, and a crackle
declick can step at the mapped end. When the repaired tape holds new audible
clicks outside mapped non-hum spans relative to the source, this pass retries a short
continuation: one LSAR sample after each affected click, a widened crackle declick
inside the guard's fade, then a short fade of each clip end back toward the
source. A candidate is kept only when every mapped event
is inaudible and the new-click count falls.
"""

from collections import deque
from contextvars import ContextVar
from itertools import product

import numpy as np

from modules import defect_impulses, defect_map, event_repair, verified_attempts, verified_window

CLICK_POST = 1
CRACKLE_EXTRAS = (2, 4, 6, 8, 12)
CRACKLE_THRESHOLDS = (4.0, 3.0, 2.0, 1.5)
CRACKLE_RETRY = (1.5, 3)
CLIP_FADES = (1, 2, 4, 8, 3, 6, 12, 16)
# One channel's latest whole-tape click scans, `(array, runs)`: the source, the repair so far and the current trial.
SCANS_KEPT = 3
_SCANS = ContextVar("verified_settle_scans", default=None)


def settle(original, repaired, events, rate, offset_db, excess):
    """`repaired`, or a settled copy when that copy clears new edge clicks."""
    if repaired.shape[1] == 1:
        return _settle_track(original, repaired, events, rate, offset_db, excess)
    return _settle_channels(original, repaired, events, rate, offset_db, excess)


def _settle_channels(original, repaired, events, rate, offset_db, excess):
    result = repaired
    for channel in range(repaired.shape[1]):
        track = slice(channel, channel + 1)
        local = _channel_events(events, channel)
        current = repaired[:, track]
        settled = _settle_track(original[:, track], current, local, rate, offset_db, excess)
        if settled is not current:
            result = repaired.copy() if result is repaired else result
            result[:, track] = settled
    return result


def _channel_events(events, channel):
    """Remap this channel's events to a one-column view."""
    return [dict(e, channel=0) for e in events if e.get("channel") in (None, channel)]


def _settle_track(original, repaired, events, rate, offset_db, excess):
    """`_settle_scanned` with each array scanned once: every trial read the unchanged source and repair again."""
    token = _SCANS.set(deque(maxlen=SCANS_KEPT))
    try:
        return _settle_scanned(original, repaired, events, rate, offset_db, excess)
    finally:
        _SCANS.reset(token)


def _settle_scanned(original, repaired, events, rate, offset_db, excess):
    """Match and retry clicks on one channel without cancellation across channels."""
    if _new_count(original, repaired, events, rate, offset_db) == 0:
        return repaired
    held = _protect_transients(original, repaired, events, rate, offset_db, excess)
    held = _next_settle(original, held, events, rate, offset_db, excess, _click_edges)
    held = _next_settle(original, held, events, rate, offset_db, excess, _crackle_edges)
    return _next_settle(original, held, events, rate, offset_db, excess, _clip_edges)


def _next_settle(original, repaired, events, rate, offset_db, excess, step):
    """`repaired` when no new click remains, else `step`'s settled copy."""
    runs = verified_window.SpanIndex()
    for start, stop in _outside_new(original, repaired, events, rate, offset_db):
        runs.add(start, stop, True)
    affected = [event for event in events if _near_edge(event, runs)]
    if not affected:
        return repaired
    return step(original, repaired, events, rate, offset_db, excess, affected)


def _near_edge(event, runs):
    """A join can affect the predictor for one AR history beyond the edit."""
    start, stop = int(event["start"]), int(event["end"])
    history = defect_impulses.AR_ORDER
    if event["type"] == "click":
        return any(runs.hits(stop, stop + CLICK_POST + history))
    if event["type"] == "clip":
        # A crest changes the fitted predictor across its entire analysis frame.
        frame = defect_impulses.AR_FRAME
        return any(runs.hits(start // frame * frame - history, ((stop - 1) // frame + 1) * frame + history))
    margin = max(CRACKLE_EXTRAS) if event["type"] == "crackle" else 0
    return any(runs.hits(start - margin - history, start)) or any(runs.hits(stop, stop + margin + history))


def _click_edges(original, repaired, events, rate, offset_db, excess, affected):
    """One LSAR sample after each affected click, kept when it settles and mapped events stay clear."""
    if not any(event.get("type") == "click" for event in affected):
        return repaired
    trial = _post_clicks(repaired, affected)
    return trial if _accepted(original, repaired, trial, events, rate, offset_db, excess) else repaired


def _crackle_edges(original, repaired, events, rate, offset_db, excess, affected):
    """The first widened crackle declick that settles new clicks, else `repaired`."""
    if not any(event.get("type") == "crackle" for event in affected):
        return repaired
    for extra, threshold, passes in _crackle_grid():
        trial = _wide_crackle(repaired, affected, rate, extra, threshold, passes)
        if _accepted(original, repaired, trial, events, rate, offset_db, excess):
            return trial
    return repaired


def _crackle_grid():
    """Widened crackle retries, gentlest first."""
    for extra in CRACKLE_EXTRAS:
        for threshold in CRACKLE_THRESHOLDS:
            yield extra, threshold, 1
        yield extra, CRACKLE_RETRY[0], CRACKLE_RETRY[1]


def _clip_edges(original, repaired, events, rate, offset_db, excess, affected):
    """The first clip-end fade that settles new clicks, else `repaired`."""
    if not any(event.get("type") == "clip" for event in affected):
        return repaired
    for power, fade in product((1, 2, 4, 0.5), CLIP_FADES):
        trial = _fade_clips(original, repaired, affected, fade, power)
        if _accepted(original, repaired, trial, events, rate, offset_db, excess):
            return trial
    return repaired


def _fade_clips(original, repaired, events, fade, power=1):
    """`repaired` with each clip span's ends faded toward `original`."""
    out = np.array(repaired, dtype=np.float32, copy=True)
    for event in events:
        if event.get("type") == "clip":
            for channel in verified_attempts._channels(event, out.shape[1]):
                _fade_one(original[:, channel], out[:, channel], event, fade, power)
    return out


def _fade_one(original, audio, event, fade, power=1):
    """Fade `fade` samples at each end of `event` toward `original`."""
    start, stop = int(event["start"]), int(event["end"])
    count = min(fade, max(0, (stop - start) // 2))
    for index in range(count):
        weight = ((index + 1) / (count + 1)) ** power
        audio[stop - 1 - index] = (1.0 - weight) * original[stop - 1 - index] + weight * audio[stop - 1 - index]
        audio[start + index] = (1.0 - weight) * original[start + index] + weight * audio[start + index]


def _post_clicks(audio, events):
    """`audio` with one LSAR sample after each affected click span."""
    out = np.array(audio, dtype=np.float32, copy=True)
    for event in events:
        if event.get("type") == "click":
            _post_one(out, event)
    return out


def _post_one(audio, event):
    """LSAR the sample just after `event` on the mapped channels."""
    stop = int(event["end"])
    if stop >= len(audio):
        return
    low, high = max(0, stop - 256), min(len(audio), stop + CLICK_POST + 256)
    for channel in verified_attempts._channels(event, audio.shape[1]):
        window = audio[low:high, channel].astype(float)
        event_repair.interpolate(window, stop - low, stop - low + CLICK_POST, 16)
        audio[stop, channel] = window[stop - low]


def _wide_crackle(audio, events, rate, extra, threshold, passes):
    """Declick each crackle span widened by `extra` samples."""
    out = np.array(audio, dtype=np.float32, copy=True)
    for event in events:
        if event.get("type") == "crackle":
            _wide_one(out, event, rate, extra, threshold, passes)
    return out


def _wide_one(audio, event, rate, extra, threshold, passes):
    """Declick one widened crackle span in place."""
    wide = _widened(event, len(audio), extra)
    low, high = verified_window.bounds(wide, rate, len(audio))
    local = verified_window.remap(wide, low)
    nxt = verified_attempts._declick_passes(audio[low:high], local, rate, threshold, passes)
    if nxt is None:
        return
    start, stop = int(wide["start"]), int(wide["end"])
    audio[start:stop] = nxt[slice(start - low, stop - low)]


def _widened(event, length, extra):
    """`event` with `extra` samples either side, clamped to the file."""
    start = max(0, int(event["start"]) - extra)
    stop = min(length, int(event["end"]) + extra)
    return {**event, "start": start, "end": stop}


def _accepted(original, before, trial, events, rate, offset_db, excess):
    """Require fewer outside clicks and silence from every mapped defect."""
    if _new_count(original, trial, events, rate, offset_db) >= _new_count(original, before, events, rate, offset_db):
        return False
    after = _reader(trial, rate, offset_db, excess)
    return all(after(event) <= 0.0 for event in events)


def _reader(audio, rate, offset_db, excess):
    """Reuse each channel's extrema across all clip checks of this trial."""
    peaks = {}

    def read(event):
        if event["type"] != "clip":
            return excess(audio, event, rate, offset_db)
        channel = event.get("channel")
        if channel not in peaks:
            signal = audio.mean(axis=1, dtype=float) if channel is None else audio[:, channel]
            peaks[channel] = float(signal.max()), float(signal.min())
        low, high = verified_window.bounds(event, rate, len(audio))
        return excess(audio[low:high], verified_window.remap(event, low), rate, offset_db, (low, peaks[channel]))

    return read


def _new_count(original, repaired, events, rate, offset_db):
    """Count unmatched audible spans, even when another peak disappeared."""
    return sum(1 for _ in _outside_new(original, repaired, events, rate, offset_db))


def _outside_new(original, repaired, events, rate, offset_db):
    """Yield unmatched audible runs outside non-tonal spans."""
    mapped = verified_window.SpanIndex()
    for event in events:
        # A tonal bed can cover the entire tape without explaining any impulse.
        if event.get("type") != "hum":
            mapped.add(int(event["start"]), int(event["end"]), True)
    before = _scanned(original, mapped, rate, offset_db)
    return _new_runs(before, _scanned(repaired, mapped, rate, offset_db))


def _scanned(audio, mapped, rate, offset_db):
    """`_outside` of `audio`, kept while its channel settles: the map and the level are the channel's, and no array is
    written after its first scan. A kept entry holds its array, so an identity never names another one."""
    held = _SCANS.get()
    if held is None:
        return _outside(audio, mapped, rate, offset_db)
    own = _taken(held, audio)
    runs = own[0][1] if own else _outside(audio, mapped, rate, offset_db)
    held.append((audio, runs))
    return runs


def _taken(held, audio):
    """Takes `audio`'s entry out of `held`: its scan goes back last, so the source and the repair outlive the refused
    trials."""
    entries = list(held)
    held.clear()
    held.extend(entry for entry in entries if entry[0] is not audio)
    return [entry for entry in entries if entry[0] is audio]


def _unmatched(before, after):
    """Match ordered, disjoint detector runs once each, allowing a peak to move inside its run."""
    return sum(1 for _ in _new_runs(before, after))


def _new_runs(before, after):
    """Yield the actual unmatched runs so a tonal repair can protect transients."""
    previous = iter(before)
    held = next(previous, None)
    for start, stop in after:
        held = _advance(previous, held, start)
        if held is None or held[0] >= stop:
            yield start, stop
        else:
            held = next(previous, None)


def _advance(previous, held, start):
    while held is not None and held[1] <= start:
        held = next(previous, None)
    return held


def _outside(audio, mapped, rate, offset_db):
    """Audible detector spans outside the map, in sample order."""
    block = defect_map._block_frames(rate)
    context = int(defect_map.CONTEXT_S * rate)
    result = []
    for start in range(0, len(audio), block):
        stop = min(start + block, len(audio))
        low = max(0, start - context)
        mono = audio[slice(low, stop + context)].mean(axis=1, dtype=np.float64)
        clicks = defect_impulses.click_events(mono, rate, low, (start, stop), 0, offset_db)
        result.extend(_unmapped(clicks, mapped))
    return result


def _unmapped(clicks, mapped):
    audible = [(click["start"], click["end"]) for click in clicks if click["meta"].get("audible")]
    return [(lo, hi) for lo, hi in audible if not any(mapped.hits(lo, hi))]


def _protect_transients(original, repaired, events, rate, offset_db, excess):
    """Ease back hum removal where it exposes a previously masked transient."""
    if not any(event["type"] == "hum" for event in events):
        return repaired
    tones, excluded = _tone_index(events)
    before = _outside(original, excluded, rate, offset_db)
    after = _outside(repaired, excluded, rate, offset_db)
    trial = repaired.copy()
    for start, stop in _new_runs(before, after):
        _restore_context(original, trial, start, stop, rate, tones, excluded)
    return trial if _accepted(original, repaired, trial, events, rate, offset_db, excess) else repaired


def _restore_context(original, trial, start, stop, rate, tones, excluded):
    """Preserve the detector frame and adjacent spread estimates with a smooth join."""
    frame = defect_impulses.AR_FRAME
    margin = 2 * defect_impulses.MAD_BLOCK
    fade = max(1, round(0.01 * rate))
    left = (max(0, start - margin) // frame) * frame - defect_impulses.AR_ORDER
    right = ((stop + margin + frame - 1) // frame) * frame
    low, high = max(0, left - fade), min(len(trial), right + fade)
    if any(excluded.hits(low, high)):
        return
    for event in tones.hits(low, high):
        lo, hi = max(low, event["start"]), min(high, event["end"])
        if hi > lo:
            _blend_source(original, trial, lo, hi, left, right, fade, event)


def _blend_source(original, trial, lo, hi, left, right, fade, event):
    indices = np.arange(lo, hi)
    distance = np.maximum(0, np.maximum(left - indices, indices - right))
    weight = 0.5 - 0.5 * np.cos(np.pi * distance / fade)
    for channel in verified_attempts._channels(event, trial.shape[1]):
        source = original[lo:hi, channel]
        trial[lo:hi, channel] = source + weight * (trial[lo:hi, channel] - source)


def _tone_index(events):
    """Index tonal spans separately from other repairs that must remain intact."""
    tones = verified_window.SpanIndex()
    excluded = verified_window.SpanIndex()
    for event in events:
        if event["type"] != "hum":
            excluded.add(event["start"], event["end"], True)
        else:
            tones.add(event["start"], event["end"], event)
    return tones, excluded
