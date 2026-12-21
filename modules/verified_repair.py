"""Verified repair: pass 2's mapped defects repaired once on the source and checked by the ear.

Key `two_pass_verified_repair` (off: every byte unchanged). On the pre-conditioned whole-tape
source the planned candidates share, every audible mapped click, crackle, dropout, clip run and
hum span is repaired once. After each repair the ear's residual is read; a still-audible event
escalates (wider span, lower local threshold, LSAR, gap-wise Burg, similarity copy). The attempt
with the lowest audible residual is kept, or the original when none is better. An attempt that
changes samples outside its span plus fade, moves the surroundings more than 0.5 dB per octave,
or leaves a hole more than 3 dB under the local programme is refused. Untouched samples stay
bit-identical.

Both planned candidates take that same repaired source, cached on disk and computed once. The
engines' own repairs of those events are skipped. The noise print is learned after it. The
incumbent is never changed. After denoising, an event the cleaning unmasked is repaired once
more on that candidate's output. The gate still compares against the original source.
"""

import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf

from modules import config as cfg
from modules import defect_audibility, event_repair, verified_attempts, verified_guard
from modules.ear import defect_excess
from modules.hygiene import atomic_target
from modules.utils import log_msg

KINDS = frozenset({"click", "crackle", "dropout", "clip", "hum"})
CACHE_DIR = "verified_repair"
DONE_KEY = "verified_repair_done"
MAP_KEY = "verified_repair_map"
INCUMBENT = "incumbent"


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


def after_engine(output, strategy, folder):
    """The engine output with unmasked mapped events repaired once more; `output` with the key off."""
    if not enabled(strategy) or _is_incumbent(folder):
        return output
    defect_map = _map_of(strategy)
    if defect_map is None:
        return output
    return repair_file(output, Path(folder) / CACHE_DIR / "unmask", defect_map, label="Verified Unmask")


def skip_engine_repairs(strategy):
    """Whether the engines' own repairs of verified events must be skipped."""
    return isinstance(strategy, dict) and bool(strategy.get(DONE_KEY)) and _map_of(strategy) is not None


def cached_repair(source_wav, strategy, cache_dir):
    """The verified-repaired `source_wav`, computed once into `cache_dir`."""
    defect_map = _map_of(strategy)
    if defect_map is None:
        return source_wav
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{_digest(source_wav, defect_map)}.wav"
    if target.is_file():
        return target
    return repair_file(source_wav, cache_dir, defect_map, target=target)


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
    log_msg(f"    [{label}] Repaired {count} audible mapped event(s).")
    return path


def repair_array(audio, rate, defect_map):
    """`(repaired copy, events kept)` of `audio` at `rate`."""
    defect_map = event_repair.load_map(defect_map)
    if defect_map is None:
        return np.array(audio, dtype=np.float32, copy=True), 0
    out = np.array(audio, dtype=np.float32, copy=True)
    offset_db = _offset_db(out)
    events = _placed(defect_map, rate, len(out))
    kept = sum(_repair_event(out, event, rate, offset_db) for event in events)
    return out, kept


def _repair_event(audio, event, rate, offset_db):
    """1 when a better attempt replaced `event`, else 0."""
    if not _audible(audio, event, rate, offset_db):
        return 0
    best, score = _best_attempt(audio, event, rate, offset_db)
    if best is audio:
        return 0
    audio[:, :] = best
    return 1


def _best_attempt(audio, event, rate, offset_db):
    """The quietest allowed attempt, or `(audio, score)` when none beats the original."""
    best, score = audio, _score(audio, event, rate, offset_db)
    for attempt in verified_attempts.attempts(audio, event, rate):
        best, score = _keep_better(audio, attempt, event, rate, offset_db, (best, score))
        if score <= 0.0:
            break
    return best, score


def _keep_better(original, attempt, event, rate, offset_db, held):
    """`held` or the attempt when it is allowed and quieter."""
    chosen = _consider(original, attempt, event, rate, offset_db, held[1])
    return held if chosen is None else chosen


def _consider(original, attempt, event, rate, offset_db, held):
    """`(faded attempt, score)` when the attempt is allowed and quieter than `held`, else None."""
    span = _repair_span(original, attempt, event)
    chosen = _quietest_join(original, attempt, event, span, rate, offset_db)
    if chosen is None or chosen[1] >= held:
        return None
    return chosen


def _quietest_join(original, attempt, event, span, rate, offset_db):
    """The allowed join of `attempt` with the lowest residual, or None."""
    held = None
    for joined in _joins(original, attempt, span, rate):
        held = _accept_join(original, joined, event, span, rate, offset_db, held)
    return held


def _joins(original, attempt, span, rate):
    """The unfaded write, and the fade when the span is programme rather than a hole."""
    plain = _write_span(original, attempt, span)
    if verified_guard.span_depth(original, span, rate) > verified_guard.HOLE_DB:
        return (plain,)
    return (plain, verified_guard.apply_fade(original, attempt, span, rate))


def _write_span(original, attempt, span):
    """`original` with `attempt`'s samples on `span`."""
    out = np.array(original, copy=True)
    start, stop = span
    out[start:stop] = attempt[start:stop]
    return out


def _accept_join(original, joined, event, span, rate, offset_db, held):
    """`held` or `joined` when it is allowed and quieter."""
    if not verified_guard.accepted(original, joined, span, rate):
        return held
    score = _score(joined, event, rate, offset_db)
    if held is None or score < held[1]:
        return joined, score
    return held


def _repair_span(original, attempt, event):
    """The mapped event, widened to every sample the attempt moved."""
    span = (int(event["start"]), int(event["end"]))
    moved = np.any(original != attempt, axis=1)
    if not moved.any():
        return span
    index = np.flatnonzero(moved)
    return min(span[0], int(index[0])), max(span[1], int(index[-1]) + 1)


def _audible(audio, event, rate, offset_db):
    """Whether `event` is still audible on `audio`."""
    return _score(audio, event, rate, offset_db) > 0.0


def _score(audio, event, rate, offset_db):
    """The ear's audible excess of `event` on the louder channel, or the mono mix for a shared event."""
    signal = _event_signal(audio, event)
    return defect_excess.event_excess(signal, event, rate, offset_db)


def _event_signal(audio, event):
    """The channel `event` names, or the mean of every channel."""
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
    start = min(int(event["start"] * ratio), frames)
    stop = min(int(np.ceil(event["end"] * ratio)), frames)
    return {**event, "start": start, "end": stop} if stop > start else None


def _offset_db(audio):
    """The SPL offset that places `audio`'s loud frames at the critical level."""
    powers = defect_audibility.frame_powers(audio)
    return defect_audibility.spl_offset_db(defect_audibility.loud_power(powers))


def _map_of(strategy):
    """The defect map verified repair reads from `strategy`."""
    if not isinstance(strategy, dict):
        return None
    held = strategy.get(MAP_KEY, strategy.get("defect_map"))
    loaded = event_repair.load_map(held)
    return loaded if _has_kinds(loaded) else None


def _has_kinds(loaded):
    """Whether `loaded` holds a verified-repair kind."""
    return loaded is not None and any(event.get("type") in KINDS for event in loaded.get("events") or ())


def _marked(strategy):
    """`strategy` marked as verified-repaired, carrying the map the engines must skip."""
    marked = dict(strategy or {})
    marked[DONE_KEY] = True
    if MAP_KEY not in marked:
        marked[MAP_KEY] = event_repair.strategy_map(strategy) or marked.get("defect_map")
    return marked


def _cache_dir(folder):
    """The shared cache folder beside the render (`two_pass/verified_repair` for a region child)."""
    return Path(folder).parent / CACHE_DIR


def _is_incumbent(folder):
    """Whether `folder` is the incumbent single-pass render."""
    return Path(folder).name == INCUMBENT


def _digest(source_wav, defect_map):
    """A stable name for the repaired cache entry."""
    digest = hashlib.sha256()
    digest.update(Path(source_wav).read_bytes())
    keys = sorted((e.get("type"), e.get("start"), e.get("end"), e.get("channel")) for e in defect_map["events"])
    digest.update(repr(keys).encode())
    return digest.hexdigest()


def _write(path, audio, rate):
    """Write `audio` as 32-bit float through a partial."""
    path = Path(path)
    with atomic_target(path) as partial:
        sf.write(str(partial), audio, rate, subtype="FLOAT")
