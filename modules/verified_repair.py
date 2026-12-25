"""Verified repair: pass 2's mapped defects repaired once on the source and checked by the ear.

Key `two_pass_verified_repair` (off: every byte unchanged). On the pre-conditioned whole-tape
source the planned candidates share, every audible mapped click, crackle, dropout, clip run and
hum span is repaired once. After each repair the ear's residual is read; a still-audible event
escalates (wider span, lower local threshold, LSAR, gap-wise Burg, similarity copy). The attempt
with the lowest audible residual is kept, or the original when none is better. An attempt that
changes samples outside its span plus fade, moves the surroundings more than 0.5 dB per octave,
leaves a hole more than 3 dB under the local programme, fails the ear's clear-to-inaudible check,
or is less consistent with its edges than the original is refused. Untouched samples stay
bit-identical.

Each event is scored and tried on a bounded window (the span plus the context its methods and
readings need). Only the changed span is written back. Independent non-overlapping events run
in parallel. Both planned candidates take that same repaired source, cached on disk and computed
once under a per-target lock. The engines' own repairs of those events are skipped. The noise
print is learned after it. The incumbent is never changed. After denoising, an event the
cleaning unmasked is repaired once more on that candidate's output. The gate still compares
against the original source.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from modules import config as cfg
from modules import (
    defect_audibility,
    defect_levels,
    event_repair,
    gap_similarity,
    two_pass_outcome,
    verified_attempts,
    verified_cache,
    verified_consistency,
    verified_copy,
    verified_evidence,
    verified_guard,
    verified_lag,
    verified_mutes,
    verified_pool,
    verified_settle,
    verified_window,
)
from modules.azimuth_shift import channel_delays, mirror_map, on_both, shift_by
from modules.ear import defect_excess
from modules.hygiene import atomic_target
from modules.utils import log_msg

KINDS = frozenset({"click", "crackle", "dropout", "clip", "hum"})
CLICK_PAD = 4
CRACKLE_PAD = 32
HUM_SPLIT_S = 8.0
CACHE_DIR = "verified_repair"
DONE_KEY = "verified_repair_done"
MAP_KEY = "verified_repair_map"
DELAYS_KEY = "channel_delays"
OFFSET_DB_KEY = "offset_db"
RECOVER_MUTES_KEY = "recover_mutes"
INCUMBENT = "incumbent"
WAV_PAYLOAD_LIMIT = (1 << 32) - 4096  # Reserve space for RIFF, format, fact and peak chunks.


def enabled(strategy=None):
    """Whether this render runs verified repair: the key, or a strategy the parent already marked."""
    if isinstance(strategy, dict) and strategy.get(DONE_KEY):
        return True
    return bool(cfg.TWO_PASS_VERIFIED_REPAIR)


def after_precondition(clean, strategy, folder):
    """`(repaired source, strategy)` after pre-conditioning; `(clean, strategy)` with the key off."""
    if not cfg.TWO_PASS_VERIFIED_REPAIR or _is_incumbent(folder):
        return clean, strategy
    repaired = cached_repair(clean, strategy, _cache_dir(folder))
    return repaired, _marked(strategy)


def after_engine(output, strategy, folder, moved_from=None, source=None):
    """The engine output with unmasked mapped events repaired once more; `output` with the key off.

    `moved_from` is the input of an engine that aligns the channels itself (cathar): the events follow that move too.
    `source` is any engine's input: the neural stage answers a mono one in stereo, and its events then lie on both sides.
    """
    if not enabled(strategy) or _is_incumbent(folder):
        return output
    if _map_of(strategy) is None:
        return output
    defect_map = _map_of(strategy, _engine_lags(moved_from, output))
    if _answered_in_stereo(source, output):
        defect_map = on_both(defect_map)
    return repair_file(output, Path(folder) / CACHE_DIR / "unmask", defect_map, label="Verified Unmask")


def _answered_in_stereo(source, output):
    """Whether the engine turned a mono `source` into a stereo `output`."""
    return source is not None and sf.info(str(source)).channels < sf.info(str(output)).channels


def _engine_lags(moved_from, output):
    """The samples the engine moved each channel by; zeros for one that never moves them."""
    if moved_from is None or not cfg.CATHAR_ENABLE_AZIMUTH:
        return 0, 0
    return verified_lag.channel_lags(moved_from, output, cfg.CATHAR_AZIMUTH_MAX_MS)


def skip_engine_repairs(strategy):
    """Whether the engines' own repairs of verified events must be skipped."""
    return isinstance(strategy, dict) and bool(strategy.get(DONE_KEY)) and _has_kinds(_map_of(strategy))


def cached_repair(source_wav, strategy, cache_dir):
    """The verified-repaired `source_wav`, computed once into `cache_dir`."""
    defect_map = _map_of(strategy)
    if defect_map is None:
        return source_wav
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{_digest(source_wav, defect_map)}.wav"
    return verified_cache.once(target, lambda: repair_file(source_wav, cache_dir, defect_map, target=target), unchanged=source_wav)


def repair_file(source_wav, output_dir, defect_map, label="Verified Repair", target=None):
    """`source_wav` with its audible mapped events repaired; `source_wav` when nothing changed."""
    audio, rate = sf.read(str(source_wav), dtype="float32", always_2d=True)
    repaired, count = repair_array(audio, rate, defect_map)
    if not count:
        log_msg(f"    [{label}] No audible mapped event needed a repair.")
        return source_wav
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = Path(target) if target is not None else output_dir / f"{Path(source_wav).stem}_verified.wav"
    _write(path, repaired, rate)
    two_pass_outcome.note_repairs(path, count)
    log_msg(f"    [{label}] Repaired {count} audible mapped event(s).")
    return path


def repair_array(audio, rate, defect_map):
    """`(repaired copy, events kept)` of `audio` at `rate`."""
    defect_map = event_repair.load_map(defect_map)
    if defect_map is None:
        return np.array(audio, dtype=np.float32, copy=True), 0
    out = np.array(audio, dtype=np.float32, copy=True)
    offset_db = _offset_db(out) if defect_map.get(OFFSET_DB_KEY) is None else float(defect_map[OFFSET_DB_KEY])
    placed = _ready(defect_map, rate, len(out))
    extra = verified_mutes.unmapped(out, rate, placed, (defect_map.get(RECOVER_MUTES_KEY, True), defect_map.get(DELAYS_KEY, (0, 0))))
    events = verified_evidence.confirmed(_free_clicks(placed + extra), out, rate)
    with verified_pool.Workers() as workers:
        kept, events = _repair_passes(audio, out, events, rate, offset_db, workers)
    if not kept:
        return out, kept
    settled = verified_settle.settle(audio, out, events, rate, offset_db, _score)
    return settled, _still_kept(kept, audio, out, settled, events)


def _still_kept(kept, original, repaired, settled, events):
    """`kept` less the repairs the settle pass put back to the original; 0 when nothing differs any more."""
    undone = 0 if settled is repaired else sum(_undone(original, repaired, settled, event) for event in events)
    if not undone:
        return kept
    return 0 if np.array_equal(settled, original) else max(1, kept - undone)


def _undone(original, repaired, settled, event):
    """Whether `event`'s span was repaired and holds the original samples again."""
    span = slice(int(event["start"]), int(event["end"]))
    changed = not np.array_equal(repaired[span], original[span])
    return changed and np.array_equal(settled[span], original[span])


def _repair_passes(original, audio, events, rate, offset_db, workers):
    """First repair, leftover widen from the original span, then a still-audible retry."""
    # Freeze the source ceiling for every retry. A rebuilt crest can become the
    # channel maximum while distant plateaus still need their first repair.
    peaks = _clip_peaks(audio, events)
    kept = _repair_events(audio, events, rate, offset_db, peaks, workers)
    wide = [_widen_leftover(audio, event, rate, offset_db) for event in events]
    _restore_widened(original, audio, events, wide)
    kept += _repair_events(audio, wide, rate, offset_db, peaks, workers)
    kept += _repair_events(audio, wide, rate, offset_db, peaks, workers)
    return kept, wide


def _restore_widened(original, audio, before, after):
    """Put the original samples back on a click or crackle span that leftover widening grew."""
    for old, new in zip(before, after):
        if old["start"] != new["start"] or old["end"] != new["end"]:
            span = slice(int(new["start"]), int(new["end"]))
            for channel in verified_attempts._channels(new, audio.shape[1]):
                audio[span, channel] = original[span, channel]


def _ready(defect_map, rate, frames):
    """Placed events, hum spans longer than 8 s split, clicks on a clip or dropout dropped."""
    placed = _placed(defect_map, rate, frames)
    split = [piece for event in placed for piece in _split_hum(event, rate)]
    return _free_clicks(split)


def _free_clicks(events):
    """`events` without a click whose span overlaps a mapped clip or dropout."""
    holds = _hold_spans(events)
    return [event for event in events if not _held_click(event, holds)]


def _hold_spans(events):
    """`(start, end)` of every mapped clip and dropout."""
    holds = verified_window.SpanIndex()
    for event in events:
        if event["type"] in ("clip", "dropout"):
            holds.add(event["start"], event["end"], event.get("channel"))
    return holds


def _held_click(event, holds):
    """Whether `event` is a click that overlaps a clip or dropout span."""
    if event.get("type") != "click":
        return False
    start, stop = int(event["start"]), int(event["end"])
    channel = event.get("channel")
    return any(owner in (None, channel) for owner in holds.hits(start, stop))


def _split_hum(event, rate):
    """Split long hum spans into balanced windows no longer than HUM_SPLIT_S."""
    if event.get("type") != "hum":
        return [event]
    start, stop = int(event["start"]), int(event["end"])
    if stop - start <= int(round(HUM_SPLIT_S * rate)):
        return [event]
    mid = (start + stop) // 2
    return _split_hum({**event, "end": mid}, rate) + _split_hum({**event, "start": mid}, rate)


def _widen_leftover(audio, event, rate, offset_db):
    """Widen a click or crackle when the padded span is still audible after the first pass."""
    if event.get("type") not in ("click", "crackle"):
        return event
    wide = _padded(event, len(audio))
    return wide if _score(audio, wide, rate, offset_db) > 0.0 else event


def _padded(event, frames):
    """`event` widened by the detector's typical shortfall, clamped to the file."""
    pad = CLICK_PAD if event.get("type") == "click" else CRACKLE_PAD
    start = max(0, int(event["start"]) - pad)
    stop = min(frames, int(event["end"]) + pad)
    return {**event, "start": start, "end": stop}


def _repair_events(audio, events, rate, offset_db, peaks, workers):
    """Repair audible events, independent windows in parallel; return how many were kept."""
    pending = _audible_events(audio, events, rate, offset_db, peaks)
    if not pending:
        return 0
    # Resolve donors before any worker changes the tape. That keeps the chosen
    # replacement independent of which neighbouring repair finishes first.
    copies = _copies(audio, pending, rate)
    kept = 0
    bounds = [verified_window.bounds(event, rate, len(audio)) for event in pending]
    # Overlapping windows must see earlier writes. Disjoint windows can share
    # a wave because neither the fit nor the guard reads beyond its bounds.
    for wave in verified_window.waves(bounds):
        kept += _repair_wave(audio, pending, copies, wave, rate, offset_db, peaks, workers)
    return kept


def _clip_peaks(audio, events):
    channels = {e.get("channel") for e in events if e["type"] == "clip"}
    return {channel: _peaks(audio, channel) for channel in channels}


def _copies(audio, events, rate):
    """Search for missing programme within twice the normal similarity radius."""
    exclude = verified_window.SpanIndex()
    for lo, hi in verified_copy._exclude(events):
        exclude.add(lo, hi, (lo, hi))
    return [_local_copy(audio, event, rate, exclude) for event in events]


def _local_copy(audio, event, rate, exclude):
    if event["type"] != "dropout":
        return None
    margin = round(2 * gap_similarity.SIMILARITY_CONTEXT_S * rate)
    low, high = max(0, event["start"] - margin), min(len(audio), event["end"] + margin)
    shifted = [(lo - low, hi - low) for lo, hi in exclude.hits(low, high)]
    return verified_copy.plan_one(audio[low:high], verified_window.remap(event, low), rate, shifted)


def _audible_events(audio, events, rate, offset_db, peaks):
    """The events whose windowed residual is still audible, cheapest skip first."""
    return [event for event in events if _audible(audio, event, rate, offset_db, peaks)]


def _repair_wave(audio, events, copies, wave, rate, offset_db, peaks, workers):
    """Repair one wave of non-overlapping events; return how many were kept."""
    jobs = [_job(audio, events[index], copies[index], rate, offset_db, peaks) for index in wave]
    # Results stay in submission order. A result carries window-relative
    # coordinates, so applying it to the next completed event would write
    # the repair into the wrong place on the tape.
    results = workers.map(_repair_job, jobs)
    chosen = [events[index] for index in wave]
    return sum(_apply_result(audio, event, result, rate) for event, result in zip(chosen, results))


def _job(audio, event, copy_fill, rate, offset_db, peaks):
    """`(window audio, remapped event, bounds, rate, offset, copy fill, peaks)` for one event."""
    window = verified_window.bounds(event, rate, len(audio))
    local = verified_window.remap(event, window[0])
    return verified_window.extract(audio, window), local, window, rate, offset_db, copy_fill, peaks.get(event.get("channel"))


def _repair_job(job):
    """`(repaired window, kept)` of one event."""
    window, event, bounds, rate, offset_db, copy_fill, peaks = job
    ctx = (bounds[0], peaks)
    best, _score_held = _best_attempt(window, event, rate, offset_db, copy_fill, ctx)
    return best, 0 if best is window else 1


def _apply_result(audio, event, result, rate):
    """Write a kept window repair back onto `audio`; return the kept flag."""
    repaired, kept = result
    if not kept:
        return 0
    window = verified_window.bounds(event, rate, len(audio))
    verified_window.write_changed(audio, window, repaired)
    return 1


def _best_attempt(audio, event, rate, offset_db, copy_fill=None, ctx=None):
    """The quietest allowed attempt, or `(audio, score)` when none beats the original."""
    event = verified_consistency.with_prediction(audio, event, rate)
    score = _score(audio, event, rate, offset_db, ctx)
    held = (audio, score, verified_consistency.cost(audio, event, rate), 0)
    quick = _first_attempt(audio, event, rate, offset_db, copy_fill, held, ctx)
    if quick[1] <= 0:
        return quick[:2]
    for attempt in verified_attempts.attempts(audio, event, rate, copy_fill):
        held = _keep_better(audio, attempt, event, rate, offset_db, held, ctx)
    if _needs_crest(event, held):
        trial = verified_attempts.predict_crest(audio, event, rate)
        held = _keep_better(audio, trial, event, rate, offset_db, held, ctx)
    held = _prefer_copy(audio, event, rate, offset_db, copy_fill, held, ctx)
    held = _escalate_held(audio, event, rate, offset_db, held, ctx)
    return _clip_or_best(audio, event, rate, offset_db, held, ctx)


def _needs_crest(event, held):
    return event["type"] == "clip" and held[1] > 0


def _first_attempt(audio, event, rate, offset_db, copy_fill, held, ctx):
    """Try a local interpolation or the preferred dropout copy before escalation."""
    if event["type"] == "click":
        trial = verified_attempts._lsar(audio, event, rate)
    elif event["type"] == "crackle":
        return _train_attempt(audio, event, rate, offset_db, held, ctx)
    else:
        return _prefer_copy(audio, event, rate, offset_db, copy_fill, held, ctx)
    if trial is None:
        return held
    return _keep_better(audio, trial, event, rate, offset_db, held, ctx)


def _train_attempt(audio, event, rate, offset_db, held, ctx):
    """Try sparse interpolation, then remove residual clicks before the full ladder."""
    trial = verified_evidence.interpolate_train(audio, event, rate)
    chosen = _keep_better(audio, trial, event, rate, offset_db, held, ctx)
    if chosen[1] <= 0.0:
        return chosen
    extra = verified_attempts._fill_leftover_clicks(trial, event, rate)
    if extra is None:
        return held
    return _keep_better(audio, extra, event, rate, offset_db, held, ctx)


def _escalate_held(original, event, rate, offset_db, held, ctx):
    """A still-audible crackle span retried on the quietest attempt so far."""
    if held[1] <= 0.0 or event.get("type") != "crackle":
        return held
    extra = verified_attempts._fill_leftover_clicks(held[0], event, rate)
    return held if extra is None else _keep_better(original, extra, event, rate, offset_db, held, ctx)


def _prefer_copy(original, event, rate, offset_db, copy_fill, held, ctx):
    """Keep a clearing windowed dropout copy even when another fill matches neighbour energy."""
    if event.get("type") != "dropout" or copy_fill is None:
        return held
    return _clearing_copy(original, event, rate, offset_db, copy_fill, held, ctx)


def _clearing_copy(original, event, rate, offset_db, copy_fill, held, ctx):
    """The planned copy when it is allowed and inaudible, else `held`."""
    planned = verified_attempts._planned_copy(original, event, copy_fill, rate)
    seed = (original, np.inf, np.inf, np.inf)
    chosen = None if planned is None else _consider(original, planned, event, rate, offset_db, seed, ctx)
    return chosen if chosen is not None and chosen[1] <= 0.0 else held


def _clip_or_best(original, event, rate, offset_db, held, ctx):
    """`held` unless a kept rebuild is less consistent than the original."""
    rebuilt = held[0] is not original
    if rebuilt and not verified_consistency.repair_ok(original, held[0], event, rate):
        return original, _score(original, event, rate, offset_db, ctx)
    return held[0], held[1]


def _keep_better(original, attempt, event, rate, offset_db, held, ctx):
    """`held` or the attempt when it is allowed and quieter, or equally quiet and more consistent."""
    chosen = _consider(original, attempt, event, rate, offset_db, held, ctx)
    return held if chosen is None else chosen


def _consider(original, attempt, event, rate, offset_db, held, ctx):
    """`(faded attempt, score, cost)` when the attempt beats `held`, else None."""
    span = _repair_span(original, attempt, event)
    chosen = _quietest_join(original, attempt, event, span, rate, offset_db, ctx)
    if chosen is None:
        return None
    ranked = (chosen[0], chosen[1], verified_consistency.cost(chosen[0], event, rate), _changed(original, chosen[0], event))
    return ranked if _beats(ranked, held) else None


def _changed(original, attempt, event):
    """How many samples of `event`'s span `attempt` changed."""
    start, stop = int(event["start"]), int(event["end"])
    return int(np.sum(np.any(attempt[start:stop] != original[start:stop], axis=-1)))


def _beats(chosen, held):
    """Whether `chosen` is quieter than `held`, or equally quiet and less rewritten, then more consistent."""
    if chosen[1] < held[1]:
        return True
    if chosen[1] > held[1]:
        return False
    # Equal audibility does not justify replacing more programme. Prefer
    # the smaller edit, using the prediction cost only for equal sizes.
    if chosen[3] < held[3]:
        return True
    return chosen[3] == held[3] and chosen[2] < held[2]


def _quietest_join(original, attempt, event, span, rate, offset_db, ctx):
    """The allowed join of `attempt` with the lowest residual, or None."""
    held = None
    joins = _joins(original, attempt, span, rate)
    # Prefer the intact prediction when neither fade has room for a three-sample crest.
    short_clip = event["type"] == "clip" and span[1] - span[0] < 2 * defect_levels.CLIP_MIN_RUN
    for joined in reversed(joins) if short_clip else joins:
        held = _accept_join(original, joined, event, span, rate, offset_db, held, ctx)
    return held


def _joins(original, attempt, span, rate):
    """The fade first, then the unfaded write, when the span is programme rather than a hole."""
    # Crossfading against a deep mute would reintroduce the level dip.
    plain = _write_span(original, attempt, span)
    if verified_guard.span_depth(original, span, rate) > verified_guard.HOLE_DB:
        return (plain,)
    return (verified_guard.apply_fade(original, attempt, span, rate), plain)


def _write_span(original, attempt, span):
    """`original` with `attempt`'s samples on `span`."""
    out = np.array(original, copy=True)
    start, stop = span
    out[start:stop] = attempt[start:stop]
    return out


def _accept_join(original, joined, event, span, rate, offset_db, held, ctx):
    """`held` or `joined` when it is allowed, clears the ear, and is quieter."""
    score = _score(joined, event, rate, offset_db, ctx)
    before = _score(original, event, rate, offset_db, ctx)
    if not verified_guard.clears_audible(before, score):
        return held
    if not _join_allowed(original, joined, event, span, rate):
        return held
    if held is None or score < held[1]:
        return joined, score
    return held


def _join_allowed(original, joined, event, span, rate):
    """Whether the guard accepts `joined` and the rebuild is no less consistent."""
    if event["type"] == "clip":
        # A fade outside the mapped plateau cannot by itself restore its crest.
        region = slice(event["start"], event["end"])
        if np.array_equal(_event_signal(original[region], event), _event_signal(joined[region], event)):
            return False
    if not verified_guard.accepted(original, joined, span, rate):
        return False
    return verified_consistency.repair_ok(original, joined, event, rate)


def _repair_span(_original, _attempt, event):
    """The mapped event: widening may inform a fill, but only the mapped span is written."""
    return int(event["start"]), int(event["end"])


def _audible(audio, event, rate, offset_db, peaks):
    """Whether `event` is still audible on `audio`."""
    low, high = verified_window.bounds(event, rate, len(audio))
    local = verified_window.remap(event, low)
    return _score(audio[low:high], local, rate, offset_db, (low, peaks.get(event.get("channel")))) > 0.0


def _score(audio, event, rate, offset_db, ctx=None):
    """Score the named channel, pooling channel power for shared dropouts."""
    if ctx is None and event["type"] != "clip":
        low, high = verified_window.bounds(event, rate, len(audio))
        audio, event = audio[low:high], verified_window.remap(event, low)
    signal = _event_signal(audio, event)
    if event["type"] == "clip":
        # Pass extrema as metadata. Appending a peak to the window would
        # create a false neighbour for a plateau at the tape end.
        return verified_window.clip_excess(signal, event, rate, offset_db, None if ctx is None else ctx[1])
    return defect_excess.event_excess(signal, event, rate, offset_db)


def _peaks(audio, channel=None):
    """File-wide extrema of the same signal used to score this clip."""
    mono = _event_signal(audio, {"channel": channel})
    return float(np.max(mono)), float(np.min(mono))


def _shared_dropout(event):
    return event.get("type") == "dropout" and event.get("channel") is None


def _event_signal(audio, event):
    """Keep all channels for shared dropout power, otherwise use the named channel or mix."""
    # The reader measures mean squared samples. Mixing first would silence
    # an inverted pair even on both sides of the gap.
    if _shared_dropout(event):
        return audio
    channel = event.get("channel")
    if isinstance(channel, int) and not isinstance(channel, bool) and 0 <= channel < audio.shape[1]:
        return np.asarray(audio[:, channel], dtype=np.float64)
    return np.asarray(audio, dtype=np.float64).mean(axis=1)


def _placed(defect_map, rate, frames):
    """The map's verified kinds, scaled to `rate` and clamped to `frames`."""
    ratio = rate / float(defect_map["sample_rate"])
    placed = [_place(event, ratio, frames) for event in defect_map["events"] if event.get("type") in KINDS]
    return [event for event in placed if event is not None]


def _place(event, ratio, frames):
    """`event` on the audio's timeline, or None when empty."""
    start = max(0, min(int(event["start"] * ratio), frames))
    stop = min(int(np.ceil(event["end"] * ratio)), frames)
    return {**event, "start": start, "end": stop} if stop > start else None


def _offset_db(audio):
    """The SPL offset that places `audio`'s loud frames at the critical level."""
    powers = defect_audibility.frame_powers(audio)
    return defect_audibility.spl_offset_db(defect_audibility.loud_power(powers))


def _map_of(strategy, lags=(0, 0)):
    """The defect map verified repair reads from `strategy`, on the pre-conditioned audio it repairs.

    The only place verified repair moves events by the azimuth delay: both keys hold the source's own positions.
    `lags` are the samples an engine moved each channel by after that.
    """
    if not isinstance(strategy, dict):
        return None
    held = mirror_map(event_repair.load_map(strategy.get(MAP_KEY, strategy.get("defect_map"))), strategy)
    delays = tuple(delay + lag for delay, lag in zip(channel_delays(strategy), lags))
    if held is None or not any(delays):
        return held
    # A mute the map missed is found on the delayed audio, where only the delays tell its true edges.
    return {**shift_by(held, delays), DELAYS_KEY: delays}


def _has_kinds(loaded):
    """Whether `loaded` holds a verified-repair kind."""
    return loaded is not None and any(event.get("type") in KINDS for event in loaded.get("events") or ())


def _marked(strategy):
    """`strategy` marked as verified-repaired, carrying the unshifted map of the events the engines must skip."""
    marked = dict(strategy or {})
    marked[DONE_KEY] = True
    if MAP_KEY not in marked:
        marked[MAP_KEY] = marked.get("defect_map")
    return marked


def _cache_dir(folder):
    """The shared cache folder beside the render (`two_pass/verified_repair` for a region child)."""
    return Path(folder).parent / CACHE_DIR


def _is_incumbent(folder):
    """Whether `folder` is the incumbent single-pass render."""
    return Path(folder).name == INCUMBENT


def _digest(source_wav, defect_map):
    """A stable name for the repaired cache entry."""
    with Path(source_wav).open("rb") as source:
        digest = hashlib.file_digest(source, "sha256")
    # Placement depends on the map rate and eligibility on event metadata.
    digest.update(verified_cache.REVISION.encode())
    digest.update(json.dumps(defect_map, sort_keys=True, separators=(",", ":")).encode())
    return digest.hexdigest()


def _write(path, audio, rate):
    """Write `audio` as 32-bit float through a unique partial, published atomically."""
    path = Path(path)
    with atomic_target(path, unique=True) as partial:
        container = "RF64" if audio.size * np.dtype("float32").itemsize > WAV_PAYLOAD_LIMIT else "WAV"
        sf.write(str(partial), audio, rate, format=container, subtype="FLOAT")
        frames = sf.info(str(partial)).frames
        if frames != len(audio):
            raise OSError(f"Verified repair wrote {frames} frames, expected {len(audio)}")
