"""Settle new audible clicks a verified repair left at a mapped span's edge.

A click fill can unmask a programme transient just past the span, and a crackle
declick can step at the mapped end. When the repaired tape holds new audible
clicks outside mapped non-hum spans relative to the source, this pass retries a short
continuation: one LSAR sample after each affected click, a widened crackle declick
inside the guard's fade, a short fade of each clip end back toward the
source, then a filled dropout's joins solved again. A candidate is kept only when every mapped event
is inaudible and the new-click count falls. When clicks are left and some mapped
event was audible already, the same retries run again and may leave that event as
loud as it was, never louder. When clicks are left even then, the repairs beside
them are put back to the original samples, kept only when the count falls and no
mapped event gets louder than it was, or than the original for an undone one.

Each retry costs one scan, and only of the detector blocks whose samples it changed.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np

from modules import defect_impulses, defect_map, event_repair, verified_attempts, verified_joins, verified_window

CLICK_POST = 1
CRACKLE_EXTRAS = (2, 4, 6, 8, 12)
CRACKLE_THRESHOLDS = (4.0, 3.0, 2.0, 1.5)
CRACKLE_RETRY = (1.5, 3)
CLIP_FADES = (1, 2, 4, 8, 3, 6, 12, 16)
UNDO_TIE_DB = 0.5  # An undone event holds its original samples: only its neighbours' repairs move its reading.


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


@dataclass(frozen=True)
class _Track:
    """One channel's original, its mapped events and the clicks the original held outside them."""

    original: np.ndarray
    events: list
    rate: int
    offset_db: float
    excess: object
    mapped: verified_window.SpanIndex
    blocks: list


@dataclass(frozen=True)
class _Held:
    """A repaired channel, its outside clicks per detector block, and the runs the original did not have."""

    audio: np.ndarray
    blocks: list
    runs: list


def _track(original, events, rate, offset_db, excess=None):
    mapped = verified_window.SpanIndex()
    for event in events:
        # A tonal bed can cover the entire tape without explaining any impulse.
        if event.get("type") != "hum":
            mapped.add(int(event["start"]), int(event["end"]), True)
    return _Track(original, events, rate, offset_db, excess, mapped, _outside_blocks(original, mapped, rate, offset_db))


def _look(track, audio, known=None):
    """`audio` with its new outside clicks; `known`, already scanned, spares every block it shares with `audio`."""
    seen = (track.original, track.blocks) if known is None else (known.audio, known.blocks)
    blocks = _outside_blocks(audio, track.mapped, track.rate, track.offset_db, seen)
    return _Held(audio, blocks, list(_new_runs(_flat(track.blocks), _flat(blocks))))


def _settle_track(original, repaired, events, rate, offset_db, excess):
    """Match and retry clicks on one channel without cancellation across channels."""
    track = _track(original, events, rate, offset_db, excess)
    held = _look(track, repaired)
    if held.runs:
        held = _retried(track, held, _all_silent)
    if held.runs and not _all_silent(track, held, held):
        held = _retried(track, held, _none_louder)
    return _undone(track, held, repaired).audio if held.runs else held.audio


def _retried(track, held, allowed):
    """`held` after each kind of retry, a trial kept when `allowed` and its new-click count falls."""
    held = _protect_transients(track, held, allowed)
    for step in (_click_edges, _crackle_edges, _clip_edges, _dropout_joins):
        held = _next_settle(track, held, allowed, step)
    return held


def _next_settle(track, held, allowed, step):
    """`held` when no new click remains, else `step`'s settled copy."""
    affected = _affected(track, held, _near_edge)
    return step(track, held, allowed, affected) if affected else held


def _affected(track, held, near):
    """The events `near` a new click of `held`."""
    runs = verified_window.SpanIndex()
    for start, stop in held.runs:
        runs.add(start, stop, True)
    return [event for event in track.events if near(event, runs)]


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


def _click_edges(track, held, allowed, affected):
    """One LSAR sample after each affected click, kept when it settles and mapped events stay clear."""
    if not _any_of("click", affected):
        return held
    return _accepted(track, held, _post_clicks(held.audio, affected), allowed) or held


def _any_of(kind, events):
    return any(event.get("type") == kind for event in events)


def _crackle_edges(track, held, allowed, affected):
    """The first widened crackle declick that settles new clicks, else `held`."""
    if not _any_of("crackle", affected):
        return held
    trials = (_wide_crackle(held.audio, affected, track.rate, *step) for step in _crackle_grid())
    return _first_accepted(track, held, trials, allowed)


def _first_accepted(track, held, trials, allowed):
    """The first of `trials` that is accepted, else `held`."""
    seen = (_accepted(track, held, trial, allowed) for trial in trials)
    return next((found for found in seen if found is not None), held)


def _crackle_grid():
    """Widened crackle retries, gentlest first."""
    for extra in CRACKLE_EXTRAS:
        for threshold in CRACKLE_THRESHOLDS:
            yield extra, threshold, 1
        yield extra, CRACKLE_RETRY[0], CRACKLE_RETRY[1]


def _clip_edges(track, held, allowed, affected):
    """The first clip-end fade that settles new clicks, else `held`."""
    if not _any_of("clip", affected):
        return held
    steps = product((1, 2, 4, 0.5), CLIP_FADES)
    trials = (_fade_clips(track.original, held.audio, affected, fade, power) for power, fade in steps)
    return _first_accepted(track, held, trials, allowed)


def _dropout_joins(track, held, allowed, affected):
    """Each filled dropout's joins solved again (`verified_joins`) where that settles new clicks."""
    for event in affected:
        if event["type"] == "dropout":
            held = _first_accepted(track, held, verified_joins.trials(held.audio, event), allowed)
    return held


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


def _accepted(track, held, trial, allowed):
    """`trial` scanned, when it leaves fewer outside clicks and `allowed` passes the mapped defects, else None."""
    seen = _look(track, trial, held)
    return seen if len(seen.runs) < len(held.runs) and allowed(track, held, seen) else None


def _all_silent(track, _held, seen):
    """Whether every mapped defect of `seen` is inaudible."""
    after = _levels(track, seen.audio)
    return all(after(event) <= 0.0 for event in track.events)


def _none_louder(track, held, seen):
    """Whether every mapped defect of `seen` is inaudible, or no louder than `held` left it.

    One event no repair can silence would otherwise veto every retry on its channel.
    """
    return _within(track.events, _levels(track, seen.audio), _levels(track, held.audio))


def _hum_silent(track, seen):
    """Whether every mapped hum span of `seen` is inaudible."""
    after = _levels(track, seen.audio)
    return all(after(event) <= 0.0 for event in track.events if event["type"] == "hum")


def _levels(track, audio):
    """The reader of each mapped event's audible excess on `audio`."""
    return _reader(audio, track.rate, track.offset_db, track.excess)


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
    return _flat(_outside_blocks(audio, mapped, rate, offset_db))


def _flat(blocks):
    return [run for block in blocks for run in block]


def _outside_blocks(audio, mapped, rate, offset_db, known=None):
    """The audible outside spans each detector block owns.

    `known`, an `(audio, blocks)` pair of the same length, lends its reading of a block whose samples, context
    included, are the same: the detector reads nothing else, so the result is the one a scan would give.
    """
    block = defect_map._block_frames(rate)
    context = int(defect_map.CONTEXT_S * rate)
    result = []
    for index, start in enumerate(range(0, len(audio), block)):
        stop = min(start + block, len(audio))
        low = max(0, start - context)
        window = slice(low, stop + context)
        if known is not None and np.array_equal(known[0][window], audio[window]):
            result.append(known[1][index])
            continue
        mono = audio[window].mean(axis=1, dtype=np.float64)
        clicks = defect_impulses.click_events(mono, rate, low, (start, stop), 0, offset_db)
        result.append(_unmapped(clicks, mapped))
    return result


def _unmapped(clicks, mapped):
    audible = [(click["start"], click["end"]) for click in clicks if click["meta"].get("audible")]
    return [(lo, hi) for lo, hi in audible if not any(mapped.hits(lo, hi))]


def _protect_transients(track, held, allowed):
    """Ease back hum removal where it exposes a previously masked transient; the hum itself must stay inaudible."""
    if not _any_of("hum", track.events):
        return held
    tones, excluded = _tone_index(track.events)
    trial = held.audio.copy()
    for start, stop in held.runs:
        _restore_context(track.original, trial, start, stop, track.rate, tones, excluded)
    seen = _accepted(track, held, trial, allowed)
    return seen if seen is not None and _hum_silent(track, seen) else held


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


def _undone(track, held, repaired):
    """`held` with the repairs beside its new clicks put back to the original, where that leaves fewer of them.

    A repair that swaps its defect for an audible click beside it did not help. Each is undone on its own first, the
    nearest to a click before the others, so a good repair beside the same click stays; then with the events that
    share its samples, then all that are still beside a click together. `repaired` is the channel before any retry:
    samples a retry wrote past an undone span return to it. Hum is left to `_protect_transients`.
    """
    for event in sorted(_affected(track, held, _beside), key=lambda event, runs=held.runs: _distance(event, runs)):
        for undone in _undo_steps(track.events, event):
            held = _without(track, held, repaired, undone)
    return _without(track, held, repaired, _overlapping(track.events, _affected(track, held, _beside)))


def _undo_steps(events, event):
    """`event` alone, then with the events that share its samples when there are any."""
    group = _overlapping(events, [event])
    return ([event], group) if len(group) > 1 else ([event],)


def _distance(event, runs):
    """The samples between `event` and the nearest of `runs`."""
    start, stop = _span(event)
    return min(max(start - high, low - stop, 0) for low, high in runs)


def _without(track, held, repaired, undone):
    """`held` less the `undone` repairs, when one is still beside a new click and that leaves fewer and nothing louder."""
    beside = {id(event) for event in _affected(track, held, _beside)}
    if not any(id(event) in beside for event in undone):
        return held
    trial = _put_back(track.original, held.audio, repaired, undone, _others(track.events, undone))
    return _accepted(track, held, trial, lambda *looks: _undo_allowed(*looks, undone)) or held


def _overlapping(events, chosen):
    """`chosen` with every non-hum event that shares samples with one of them: half a repair can be louder than none."""
    group = list(chosen)
    for held in group:
        group += [event for event in _others(events, group) if verified_window.overlaps(_span(event), _span(held))]
    return group


def _span(event):
    return int(event["start"]), int(event["end"])


def _undo_allowed(track, held, seen, undone):
    """Whether each of the `undone` is no louder than on the original, and every other mapped defect than in `held`."""
    chosen = {id(event) for event in undone}
    kept = [event for event in track.events if id(event) not in chosen]
    after = _levels(track, seen.audio)
    return _within(undone, after, _levels(track, track.original), UNDO_TIE_DB) and _within(kept, after, _levels(track, held.audio))


def _within(events, after, before, tie_db=0.0):
    """Whether each of `events` is inaudible, or no more than `tie_db` louder than `before` reads it."""
    return all(level <= 0.0 or level <= before(event) + tie_db for event, level in ((event, after(event)) for event in events))


def _others(events, affected):
    """The non-hum events that keep their repair."""
    undone = {id(event) for event in affected}
    return [event for event in events if event["type"] != "hum" and id(event) not in undone]


def _beside(event, runs):
    """Whether a new click stands where the detector's predictor reads `event`'s repair, on either side."""
    if event["type"] == "hum":
        return False
    if _near_edge(event, runs):
        return True
    return any(runs.hits(int(event["start"]) - defect_impulses.AR_ORDER, int(event["start"])))


def _put_back(original, audio, repaired, affected, kept):
    """`audio` with the original on each affected span and `repaired` on the margins its retries may have written."""
    out = audio.copy()
    margin = max(CRACKLE_EXTRAS)
    for event in affected:
        near = slice(max(0, int(event["start"]) - margin), int(event["end"]) + margin)
        out[near] = repaired[near]
    for event in kept:
        span = slice(int(event["start"]), int(event["end"]))
        out[span] = audio[span]
    for event in affected:
        span = slice(int(event["start"]), int(event["end"]))
        out[span] = original[span]
    return out
