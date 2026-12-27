"""The app's ear pick: which of two renders of one stretch of tape the AI human ear prefers.

Pass 2 of the two-pass restoration can render a group of scenes with both engines and keep
the one the ear prefers (`two_pass_engine_ear_pick`). This module scores a render against its
own source the way the harness does (`scripts/restoration_quality/runner.py`), on 15 s windows
hopped by 7.5 s, with the readings that live in the app (`modules/ear/`):

- ear v4's hiss readings (`hiss_programme.programme_readings`, `hiss_pause.pause_readings`):
  the hiss left under the programme and in the pauses over its masked threshold, at the
  critical playback level (`hiss_floor.L_CRIT_DB`);
- the timbre balance (`balance_metrics.balance_readings`, and `balance_metrics.top_db`, the
  harness's `balance_top_db` that `MOVE_GUARDS` reads) and the true-pause residual
  (`pause_metrics.gap_residual_readings`), and the pause depth (`pause_metrics.pause_readings`).

`RANKING` and `GUARDS` copy the speech grid `scripts/tune_grids/gold_v4.yaml` (ranking and
the absolute `bound` of each constraint; `tests/unit/test_ear_judge.py` holds them equal), and
`music_v4.yaml`'s differences are not used: on music the ranking drops the pause entries, whose
targets were read on speech. Normally a render that trips a guard is out; under
`two_pass_gate_defects`, a bound the incumbent also trips is instead held against it at the v4
jitter. Between eligible renders, the lower weighted two-sided distance wins only by more than
the summed tie bands of the readings that decide it, so a tie keeps the rule's pick. The
sibilance and learned (MOS, ASR) readings of the harness are not here: they need models the app
does not load for this.

The two-pass gates judge a group standing on its whole tape (`two_pass_gate_tape_context`, `judge_tape.TapeSide`): the
hiss context is the tape's, not the group file's. Under `two_pass_gate_strict` they also give the ranked readings with a
dead zone a tie of their own (`GATE_TIES`), so that a copy of the incumbent no listener can tell apart never wins.
"""

import tempfile
import traceback
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from modules import hygiene
from modules.ear import (
    audio_io,
    balance_metrics,
    hiss_floor,
    hiss_pause,
    hiss_programme,
    hiss_stationary,
    judge_memo,
    judge_tape,
    mute_guard,
    pause_metrics,
    source_profile,
    window_pool,
)

WINDOW_S, HOP_S = 15.0, 7.5
TAIL_PERCENTILE = 10.0
SILENCE = "silence"
SPEECH_ROUTES = ("speech", "mixed")
# reading -> (target, dead_zone, scale, weight, tie), from gold_v4.yaml's ranking.
RANKING = {
    "hiss_prog_excess_db.output.median": (0.0, 0.0, 1.0, 3.0, 0.4),
    "hiss_prog_excess_all_db.output.median": (0.0, 0.0, 1.0, 1.5, 0.45),
    "hiss_pause_excess_db.output.tail": (0.0, 0.0, 1.0, 3.0, 0.35),
    "hiss_pause_excess_db.output.median": (0.0, 0.0, 1.0, 1.5, 0.35),
    "balance_tilt_db_oct.output.median": (0.0, 2.25, 0.1, 1.5, 0.0),
    "balance_presence_db.output.median": (0.0, 2.25, 0.1, 1.5, 0.0),
    "balance_body_db.output.median": (0.0, 2.35, 0.1, 1.5, 0.0),
    "pause_depth_db.delta.median": (18.975, 16.025, 1.0, 1.0, 0.0),
    "gap_mod_dist_db.output.median": (0.0, 10.0, 1.2, 1.0, 0.0),
    "gap_island_kurt.output.median": (0.0, 1.85, 0.1, 1.0, 0.0),
}
SPEECH_ONLY = ("pause_depth_db", "gap_mod_dist_db", "gap_island_kurt")
# reading -> (worse, bound), from gold_v4.yaml's constraints with an absolute bound.
GUARDS = {
    "hiss_prog_margin_db.delta.median": ("up", 0.35),
    "hiss_pause_margin_db.delta.tail": ("up", 0.35),
    "hiss_room_delta_db.output.median": ("down", -54.0),
    "hiss_pump_db.output.median": ("up", 12.0),
    "hiss_prog_kept_hf_db.output.median": ("down", -6.0),
    "hiss_prog_kept_soft_db.output.median": ("down", -27.0),
    "hiss_island_kurt.output.median": ("up", 2.0),
    "gap_island_kurt.output.median": ("up", 1.85),
    "gap_mod_dist_db.output.median": ("up", 10.0),
    "balance_tilt_db_oct.output.median": ("down", -2.25),
    "balance_presence_db.output.median": ("down", -2.25),
    "balance_top_db.output.median": ("down", -1.0),
}
# reading -> (worse, max_move, bound or None), from gold_v4.yaml's constraints that carry a max_move, tripped as the
# incumbent gate trips them: worse than the incumbent (the single pass) by more than max_move, bound or not, and with a
# bound also worse and more than max_move past it; a reading the incumbent has that the candidate lost trips too. The
# gate is stricter than a loop's `reward.Constraint`, which lets a move inside the bound pass: the overnight v1.5.0
# run (2026-12-02) let cathar groups in that way, and the stitched tapes read the pump up to +11.6 dB (HT06).
MOVE_GUARDS = {
    "hiss_prog_excess_db.output.median": ("up", 0.4, None),
    "hiss_pause_excess_db.output.tail": ("up", 0.35, None),
    "hiss_pump_db.output.median": ("up", 3.0, 12.0),
    "hiss_prog_kept_hf_db.output.median": ("down", 1.0, -6.0),
    "hiss_prog_kept_soft_db.output.median": ("down", 0.05, -27.0),
    "hiss_island_kurt.output.median": ("up", 0.3, 2.0),
    "gap_island_kurt.output.median": ("up", 0.3, 1.85),
    "gap_mod_dist_db.output.median": ("up", 1.2, 10.0),
    "balance_top_db.output.median": ("down", 0.25, -1.0),
}
# With `two_pass_gate_strict` the gate also refuses the strict screen's hiss-worse condition
# (`scripts/confirm_presets_tally._hiss_moves`): any ranked hiss reading worse than the incumbent by more than its tie.
# The two above carry their tie as max_move already; these two ranked hiss readings have no guard of their own.
STRICT_HISS_GUARDS = {
    "hiss_prog_excess_all_db.output.median": ("up", 0.45, None),
    "hiss_pause_excess_db.output.median": ("up", 0.35, None),
}
# The v4 loop's fallback tolerance for a constraint without a measured or
# ranked jitter band (`reward.CONSTRAINT_TIE_EPSILON`).  The app has no
# per-run jitter report, so the defect gate never grants a wider tolerance.
BOUND_GUARD_JITTER = 0.01
# The gates' tie for each ranked reading the grid gives none, and the margin a win needs beyond every tie: the widest
# move of an inaudible copy (+-0.1 dB, a 0.37-sample delay, 16 bits, a soxr round trip, a fresh draw of the same floor)
# of the shipped and the planned renders of three local tapes: 360 pairs at the listener's level, 2026-12-24, each
# compared both ways, with and without its hiss readings. At the transforms' p95 four of the 1,440 comparisons still
# went to the copy; at the widest move none. They are not `RANKING` ties, which the grid owns
# (`tests/unit/test_ear_judge.py`).
GATE_TIES = {
    "balance_tilt_db_oct.output.median": 0.01,
    "balance_presence_db.output.median": 0.01,
    "balance_body_db.output.median": 0.01,
    "pause_depth_db.delta.median": 0.45,
    "gap_mod_dist_db.output.median": 1.42,
    "gap_island_kurt.output.median": 0.40,
}
MIN_MARGIN = 0.1
# The one-sided hiss readings (target 0): any value above the tie is audible hiss.
HISS_EXCESSES = tuple(key for key in RANKING if "_excess_" in key)
INCUMBENT = "incumbent"
# Which way is worse for the tail of a reading not in GUARDS (the hiss excesses: higher).
WORSE_UP = {"hiss_pause_excess_db", "hiss_prog_excess_db", "hiss_prog_excess_all_db"}


@dataclass
class Verdict:
    """One render's readings, its guard trips and its weighted distance (None when nothing could be read)."""

    readings: dict = field(default_factory=dict)
    trips: list = field(default_factory=list)
    distance: float | None = None
    tie: float = 0.0
    music: bool = False

    @property
    def passes(self):
        """Read, and no guard tripped."""
        return self.distance is not None and not self.trips


MONO_BLOCK_FRAMES = 1 << 20


SCRATCH_PREFIX = hygiene.JUDGE_SCRATCH_PREFIX


class Scratch:
    """Disk-backed arrays for one `judge` call: `allocate(length, dtype)` gives a writable `np.memmap` in `folder`
    (an empty array for no samples). The judge's whole-file signals live there instead of in RAM, and every window
    is read back from them; the arithmetic on them is the RAM arrays' (same dtype, layout and operations), so every
    reading is the same float (`tests/unit/test_ear_judge_scratch.py`)."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.count = 0

    def allocate(self, length, dtype):
        if length == 0:
            return np.empty(0, dtype=dtype)
        self.count += 1
        return np.memmap(self.folder / f"{self.count}.f{np.dtype(dtype).itemsize * 8}", dtype=dtype, mode="w+", shape=(length,))


def _mono(path, allocate=np.empty):
    """The file as float32 mono, its channels averaged block by block into one `allocate`d array: each frame's mean is
    the one the whole-file read gave, without the whole multichannel copy beside it."""
    with sf.SoundFile(str(path)) as handle:
        mono = allocate(handle.frames, np.float32)
        start = 0
        for block in handle.blocks(blocksize=MONO_BLOCK_FRAMES, dtype="float32", always_2d=True):
            stop = start + len(block)
            mono[start:stop] = block.mean(axis=1)
            start = stop
        return mono[:start], int(handle.samplerate)


def _source_info(source, output, rate, tape=None, gain_db=0.0):
    """`(HissContext, prog_bandwidth_hz, (has_tape_floor, tape_floor))` read once on the source side."""
    held = judge_tape.context(tape, rate, gain_db)
    if held is not None:
        bandwidth_hz, floor = judge_tape.balance_context(tape, rate)
        return held, bandwidth_hz, (True, floor)
    key = (judge_memo.digest(source), rate, hiss_floor.L_CRIT_DB)
    profile, anchor, loud = judge_memo.source_side(key, lambda: _source_side(source, rate))
    hiss_ctx = hiss_floor.HissContext(anchor, profile.get("brickwall_hz"), hiss_floor.L_CRIT_DB - loud, loud, hiss_floor.loud_db(output))
    return hiss_ctx, profile.get("prog_bandwidth_hz"), (False, None)


def _context(source, output, rate, tape=None, gain_db=0.0):
    """The hiss context the runner builds (`runner.hiss_context`): R0's programme band and brickwall, the anchor, the
    loud-frame levels. Without R0's band the anchor never validates and the hiss readings abstain. With `tape` the
    pair is a span of a longer tape and the context is that tape's (`judge_tape.context`)."""
    return _source_info(source, output, rate, tape, gain_db)[0]


def _source_side(source, rate):
    """`(profile, anchor, loud)`: the source's half of the hiss context."""
    profile = source_profile.capture_profile(source, rate)
    anchor = hiss_stationary.source_anchor(source, rate, profile.get("prog_bandwidth_hz"), profile.get("brickwall_hz"))
    return profile, anchor, hiss_floor.loud_db(source)


def _window_readings(src, out, rate, context, route, balance_ctx):
    """`{name: (source, output)}` of one window routed as `route`."""
    if route == SILENCE:
        return {}
    found = {**hiss_programme.programme_readings(src, out, rate, context), **hiss_pause.pause_readings(src, out, rate, context)}
    found.update(_window_balance(src, out, rate, balance_ctx))
    if route in SPEECH_ROUTES:
        found.update(pause_metrics.gap_residual_readings(src, out, rate))
        found.update(pause_metrics.pause_readings(src, out, rate))
    return found


def _window_balance(src, out, rate, balance_ctx):
    """R1's readings on one window, skipped when the source holds an analog mute (`mute_guard.holds_mute`)."""
    bandwidth_hz, mute_floor = balance_ctx
    if mute_guard.holds_mute(src, rate, mute_floor):
        return {}
    return _balance(balance_metrics.balance_readings(src, out, rate, bandwidth_hz))


def _balance(readings):
    """R1's readings paired as the runner pairs them (0 on the source side), with `balance_top_db` beside them."""
    paired = {name: (0.0, value) for name, value in readings.items()}
    paired["balance_top_db"] = (0.0, balance_metrics.top_db(readings.get("balance_presence_db"), readings.get("balance_air_db")))
    return paired


def _collect_found(collected, found):
    for name, (src_value, out_value) in found.items():
        entry = collected.setdefault(name, {"source": [], "output": [], "delta": []})
        _append(entry, src_value, out_value)


def _collect(source, output, rate, context, bandwidth_hz=None, tape_floor=(False, None)):
    """`({name: {"source": [...], "output": [...]}}, routes)` over every window."""
    windows = audio_io.windows(len(source), rate, WINDOW_S, HOP_S)
    routes = _routes(source, rate, windows)
    has_floor, floor = tape_floor
    mute_floor = floor if has_floor else mute_guard.mute_floor_db(source, rate, windows, routes)
    balance_ctx = (bandwidth_hz, mute_floor)
    collected = {}
    for found in _found_windows((source, output), rate, windows, routes, (context, balance_ctx)):
        _collect_found(collected, found)
    return collected, routes


def _jobs(windows, rate, extras):
    """`window_pool.run`'s jobs: each window's samples with its own extra."""
    slices = [window.slice_of(rate) for window in windows]
    return [(piece.start, piece.stop, extra) for piece, extra in zip(slices, extras)]


def _routes(source, rate, windows):
    """Each window's route, on the run's worker processes when they are open (`window_pool`)."""
    found = window_pool.run(_route_job, [source], _jobs(windows, rate, [rate] * len(windows)))
    if found is not None:
        return found
    return [audio_io.route_window(source[window.slice_of(rate)], rate) for window in windows]


def _route_job(pieces, rate):
    return audio_io.route_window(pieces[0], rate)


def _found_windows(pair, rate, windows, routes, contexts):
    """Each window's readings in order; `contexts` is `(hiss context, balance context)`."""
    extras = [(rate, contexts[0], route, contexts[1]) for route in routes]
    found = window_pool.run(_readings_job, pair, _jobs(windows, rate, extras))
    if found is not None:
        return found
    return (_window_readings(*(side[w.slice_of(rate)] for side in pair), *extra) for w, extra in zip(windows, extras))


def _readings_job(pieces, extra):
    return _window_readings(*pieces, *extra)


def _append(entry, src_value, out_value):
    if out_value is None or not np.isfinite(out_value):
        return
    entry["output"].append(float(out_value))
    if src_value is not None and np.isfinite(src_value):
        entry["source"].append(float(src_value))
        entry["delta"].append(float(out_value) - float(src_value))


def _worse(name):
    base = name.split(".", 1)[0]
    guard = next((worse for key, (worse, _bound) in GUARDS.items() if key.startswith(base + ".")), None)
    return guard or ("up" if base in WORSE_UP else "down")


def summarise(collected):
    """`{"<name>.<side>.<median|tail>": value}`: the median and the tail at the bad end of every reading."""
    flat = {}
    for name, sides in collected.items():
        bad_up = _worse(name) == "up"
        for side, values in sides.items():
            if values:
                flat[f"{name}.{side}.median"] = float(np.median(values))
                flat[f"{name}.{side}.tail"] = float(np.percentile(values, 100.0 - TAIL_PERCENTILE if bad_up else TAIL_PERCENTILE))
    return flat


def trips(flat):
    """The guards `flat` breaks."""
    found = []
    for key, (worse, bound) in GUARDS.items():
        value = flat.get(key)
        if value is not None and (value > bound if worse == "up" else value < bound):
            found.append(key)
    return found


def distance(flat, music=False):
    """`(weighted two-sided distance, summed tie band)` over the ranked readings `flat` carries; None when none."""
    total, tie, read = 0.0, 0.0, 0
    for key, (target, dead_zone, scale, weight, tie_band) in RANKING.items():
        value = flat.get(key)
        if _unranked(key, value, music):
            continue
        total += weight * max(0.0, abs(value - target) - dead_zone) / scale
        tie += weight * tie_band / scale
        read += 1
    return (total, tie) if read else (None, 0.0)


def _unranked(key, value, music):
    """True when `key` was not read, or is a speech-only reading on music."""
    return value is None or (music and key.split(".", 1)[0] in SPEECH_ONLY)


def _to_rate(audio, rate_in, rate_out, allocate=np.empty):
    """`audio` resampled from `rate_in` to `rate_out` (unchanged when they match), cast to float32 into an `allocate`d
    array. resample_poly runs on the whole signal as before (its FIR phases are not split)."""
    if rate_in == rate_out:
        return audio
    common = gcd(rate_in, rate_out)
    resampled = resample_poly(audio, rate_out // common, rate_in // common)
    cast = allocate(len(resampled), np.float32)
    cast[...] = resampled
    return cast


def judge(source_wav, output_wav, tape=None):
    """The `Verdict` of one render against its source (both read as mono, the render at the source's rate, aligned and
    gain-matched). `music` is the source's route majority, so two renders of one source are ranked the same way. `tape`
    (`judge_tape.TapeSide`) is the whole tape the files are a span of, whose hiss context they are then read on.

    The whole-file signals live in a scratch folder beside the render (`Scratch`), removed on return; on a failure
    the traceback's frames are cleared first, so no mapped file stays open."""
    return with_scratch(output_wav, lambda scratch: _judge_on(source_wav, output_wav, scratch.allocate, tape))


def with_scratch(output_wav, read):
    """Runs ``read(Scratch)`` with a temporary disk-backed workspace beside ``output_wav``."""
    folder = Path(tempfile.mkdtemp(prefix=SCRATCH_PREFIX, dir=Path(output_wav).parent))
    try:
        return read(Scratch(folder))
    except BaseException as exc:
        traceback.clear_frames(exc.__traceback__)
        raise
    finally:
        # Every memmap is local to the callback, gone on return; `remove_scratch` collects any cycle still holding
        # one, retries the delete Windows refuses while a view is mapped, and logs a WARNING if the folder stays (the
        # work directory's sweep removes it later, `hygiene.sweep_judge_scratch`).
        hygiene.remove_scratch(folder)


def _judge_on(source_wav, output_wav, allocate, tape=None):
    """`judge` with its whole-file arrays made by `allocate`."""
    source, rate = _source_mono(source_wav, allocate)
    output, out_rate = _mono(output_wav, allocate)
    output = _to_rate(output, out_rate, rate, allocate)
    key = (judge_memo.digest(source, output), rate, hiss_floor.L_CRIT_DB, *judge_tape.memo_key(tape))
    pair = [source, output]
    del source, output
    return judge_memo.verdict(key, lambda: _judged_handed(pair, rate, allocate, tape))


def _source_mono(source_wav, allocate):
    """The source as mono: read once per path in this run, then copied into `allocate`."""
    audio, rate = judge_memo.source_wav(str(source_wav), lambda: _mono(source_wav))
    copied = allocate(len(audio), np.float32)
    copied[:] = audio
    return copied, rate


def aligned_files(source_wav, output_wav, allocate):
    """Two files as the judge's aligned, gain-matched mono pair, plus rate, alignment and pre-alignment lengths."""
    source, rate = _mono(source_wav, allocate)
    output, output_rate = _mono(output_wav, allocate)
    output = _to_rate(output, output_rate, rate, allocate)
    lengths = (len(source), len(output))
    pair = [_widened(source, allocate), _widened(output, allocate)]
    aligned_source, aligned_output, alignment = audio_io.aligned_pair(pair.pop(0), pair.pop(0), rate, owned=True, allocate=allocate)
    return aligned_source, aligned_output, rate, alignment, lengths


def _judged_handed(pair, rate, allocate=np.empty, tape=None):
    """`_judged` on `[source, output]` handed over (the list is emptied): each side is widened to float64 and its
    float32 read dropped before the next, and the float64 pair goes to `aligned_pair` without a further copy. The same
    samples and readings as `_judged`; on a 4 h group about a third of its peak."""
    if min(len(side) for side in pair) < int(WINDOW_S * rate):
        pair.clear()
        return Verdict()
    for index, side in enumerate(pair):
        pair[index] = _widened(side, allocate)
        del side
    scales = []
    source, output = audio_io.aligned_pair(pair.pop(0), pair.pop(0), rate, owned=True, allocate=allocate, scales=scales)[:2]
    return _verdict_of(source, output, rate, tape, _gain_db(scales[0]))


def _gain_db(scale):
    """The gain match's `scale` in dB (a silent output's 0 held finite)."""
    return float(20.0 * np.log10(max(abs(scale), 1e-12)))


def _widened(side, allocate):
    """`side.astype(np.float64)` in an `allocate`d array (the exact widening, sample for sample)."""
    wide = allocate(len(side), np.float64)
    wide[...] = side
    return wide


def _judged(source, output, rate):
    """`judge` on the read signals (the source at `rate`, the output resampled to it)."""
    # The 15 s is read on the untrimmed pair, as v1.5.0 read it: `pair_alignment.guarded` trims MAX_LAG samples off
    # the aligned pair, and a group just over 15 s must stay judged.
    if min(len(source), len(output)) < int(WINDOW_S * rate):
        return Verdict()
    aligned_source, aligned_output, _alignment = audio_io.aligned_pair(source, output, rate)
    return _verdict_of(aligned_source, aligned_output, rate)


def _verdict_of(aligned_source, aligned_output, rate, tape=None, gain_db=0.0):
    """The `Verdict` of an aligned, gain-matched pair; `gain_db` is the gain match's, for the output's level on `tape`."""
    hiss_ctx, bandwidth_hz, tape_floor = _source_info(aligned_source, aligned_output, rate, tape, gain_db)
    collected, routes = _collect(aligned_source, aligned_output, rate, hiss_ctx, bandwidth_hz, tape_floor)
    flat = summarise(collected)
    music = routes.count("music") > len(routes) / 2
    total, tie = distance(flat, music)
    return Verdict(flat, trips(flat), total, tie, music)


def prefer(verdicts, default, music_from_passing=False):
    """The engine the ear keeps among `{engine: Verdict}`: `default` unless another passes every guard and wins outside
    the ties (or `default` itself tripped a guard and another did not). The route ranked on is the dict's first
    verdict's, or with `music_from_passing` (`ear_judge_prefer_music`) the default's when it passes, else the first
    passing one's."""
    passing = _passing(verdicts)
    if not passing:
        return default
    scored = _common_scores(passing, _route(verdicts, passing, default, music_from_passing))
    if not scored:
        return default if default in passing else next(iter(passing))
    return _closer(scored, default)


def _route(verdicts, passing, default, music_from_passing):
    """The music flag `prefer` ranks on: the first verdict's (off, v1.5.0's picks) or a passing one's, the default's first."""
    if not music_from_passing:
        return next(iter(verdicts.values())).music
    return passing.get(default, next(iter(passing.values()))).music


def _closer(scored, default):
    """Among `{engine: (distance, tie)}`, the closest engine when `default` is not scored or loses outside the ties."""
    best = min(scored, key=lambda engine: scored[engine][0])
    if default not in scored:
        return best
    margin = scored[default][0] - scored[best][0]
    return best if margin > max(scored[default][1], scored[best][1]) else default


def _common_scores(passing, music):
    """`{engine: (distance, tie)}` over the ranked readings every passing verdict carries (empty when they share none):
    a render whose reading abstained is not ranked on a set the other's distance does not include."""
    common = set.intersection(*(set(verdict.readings) for verdict in passing.values())) & set(RANKING)
    scores = {engine: distance(_only(verdict.readings, common), music) for engine, verdict in passing.items()}
    return {engine: score for engine, score in scores.items() if score[0] is not None}


def _only(readings, keys):
    """`readings` restricted to `keys`."""
    return {key: readings[key] for key in keys}


def _passing(verdicts):
    """The verdicts that pass every guard."""
    return {engine: verdict for engine, verdict in verdicts.items() if verdict.passes}


def move_guards():
    """The move rules the gate reads: `MOVE_GUARDS`, plus `STRICT_HISS_GUARDS` with `two_pass_gate_strict`."""
    from modules import config

    return {**MOVE_GUARDS, **STRICT_HISS_GUARDS} if config.TWO_PASS_GATE_STRICT else MOVE_GUARDS


def moved_worse(incumbent, candidate):
    """The `move_guards()` readings `candidate` trips against `incumbent` (`reward.Constraint.trips`)."""
    return [key for key, rule in move_guards().items() if _move_trips(key, incumbent, candidate, rule)]


def _finite(value):
    return value is not None and bool(np.isfinite(value))


def _move_trips(key, incumbent, candidate, rule):
    """Whether `candidate`'s `key` trips `rule` against `incumbent`: nothing when the incumbent did not read it
    (`unread_trips` holds the hiss excesses), a trip when the candidate lost it, else the move (and, with a bound, how
    far past it)."""
    held, moved = incumbent.readings.get(key), candidate.readings.get(key)
    if not _finite(held):
        return False
    return not _finite(moved) or _worse_past_limit(float(held), float(moved), rule, _bound_jitter(key))


def _bound_jitter(key):
    """How much worse a reading already past its bound may read before it trips: the guard's jitter under
    `two_pass_gate_defects`, as `bound_trips` allows it, else nothing."""
    from modules import config

    return _guard_jitter(key) if config.TWO_PASS_GATE_DEFECTS else 0.0


def _worse_past_limit(held, moved, rule, jitter=0.0):
    """Worse than `held` by more than max_move; with a bound, also worse by more than `jitter` and more than max_move
    past it."""
    worse, max_move, bound = rule
    sign = 1.0 if worse == "up" else -1.0
    move = sign * (moved - held)
    past = 0.0 if bound is None else sign * (moved - bound)
    return move > max_move or (move > jitter and past > max_move)


def prefer_over(incumbent, candidates):
    """`INCUMBENT` unless a candidate of `{name: Verdict}` passes the applicable bound rule, loses no reading, moves no
    `move_guards()` reading worse than the incumbent by more than its max_move, and wins on the readings both carry
    outside the ties; then the candidate that wins by most. An unread incumbent is kept: there is nothing to hold a
    candidate to."""
    if incumbent.distance is None:
        return INCUMBENT
    winners = _winners(incumbent, candidates)
    return max(winners, key=winners.get) if winners else INCUMBENT


def _winners(incumbent, candidates):
    """`{name: margin}` of the eligible candidates that beat `incumbent` outside the ties."""
    margins = {name: _eligible_margin(incumbent, verdict) for name, verdict in candidates.items()}
    return {name: margin for name, margin in margins.items() if margin > 0.0}


def _eligible_margin(incumbent, candidate):
    """`_margin` of an eligible candidate; 0 (no win) for an ineligible one or one with no common reading."""
    margin = _margin(incumbent, candidate) if _eligible(incumbent, candidate) else None
    return 0.0 if margin is None else margin


def _eligible(incumbent, candidate):
    """Read, and no guard of `guard_trips` tripped against the incumbent."""
    return candidate.distance is not None and not guard_trips(incumbent, candidate)


def guard_trips(incumbent, candidate):
    """Every guard key that excludes `candidate`: a bound, a lost reading, hiss the incumbent did not read, or a move."""
    found = bound_trips(incumbent, candidate) + missing_readings(incumbent, candidate)
    return list(dict.fromkeys(found + unread_trips(incumbent, candidate) + moved_worse(incumbent, candidate)))


UNREAD_TRIP = "unread on incumbent"


def unread_trips(incumbent, candidate):
    """With `two_pass_gate_strict`, the ranked hiss excesses (one-sided, target 0) the incumbent did not read and
    `candidate` reads above their tie: audible hiss with nothing to hold it to."""
    from modules import config

    if not config.TWO_PASS_GATE_STRICT:
        return []
    return [key for key in HISS_EXCESSES if _unread_excess(incumbent.readings.get(key), candidate.readings.get(key), RANKING[key][4])]


def _unread_excess(held, moved, tie):
    return not _finite(held) and _finite(moved) and float(moved) > tie


def bound_trips(incumbent, candidate):
    """The candidate's absolute-bound trips that still exclude it.

    With the defect gate off this is exactly ``candidate.trips``.  With it
    on, a bound both renders trip is held against the incumbent instead:
    only a move worse beyond the v4 jitter remains a trip.
    """
    if candidate.distance is None:
        return candidate.trips
    from modules import config

    if not config.TWO_PASS_GATE_DEFECTS:
        return candidate.trips
    return [key for key in candidate.trips if not _shared_bound_trip_allowed(incumbent, candidate, key)]


def _shared_bound_trip_allowed(incumbent, candidate, key):
    """Whether both renders trip ``key`` and the candidate is no worse beyond its jitter."""
    if not _shared_bound_trip(incumbent, key):
        return False
    held, moved = incumbent.readings.get(key), candidate.readings.get(key)
    if not all(_finite(value) for value in (held, moved)):
        return False
    worse = GUARDS[key][0]
    sign = 1.0 if worse == "up" else -1.0
    return sign * (float(moved) - float(held)) <= _guard_jitter(key)


def _shared_bound_trip(incumbent, key):
    """Whether ``key`` is a known absolute-bound trip on the incumbent."""
    return key in GUARDS and key in incumbent.trips


def _guard_jitter(key):
    """The in-app v4 jitter tolerance for ``key``."""
    ranked = RANKING.get(key)
    strict = STRICT_HISS_GUARDS.get(key)
    return max(BOUND_GUARD_JITTER, ranked[4] if ranked else 0.0, strict[1] if strict else 0.0)


MISSING_READING = "missing reading"


def missing_readings(incumbent, candidate):
    """The `GUARDS` keys `candidate` lacks (unread or not finite) while the incumbent or the candidate's source read
    them: a guard nobody read stays untripped, a lost one trips (`MISSING_READING`)."""
    return [key for key in GUARDS if not _finite(candidate.readings.get(key)) and _read_elsewhere(incumbent, candidate, key)]


def _read_elsewhere(incumbent, candidate, key):
    """Whether the incumbent read `key` or the candidate read its reading's source side (`<name>.source.median`)."""
    source = key.split(".", 1)[0] + ".source.median"
    return _finite(incumbent.readings.get(key)) or _finite(candidate.readings.get(source))


def _margin(incumbent, candidate):
    """How far `candidate` beats `incumbent` past the wider tie band, on their common ranked readings (None: none);
    under `two_pass_gate_strict` also past `MIN_MARGIN`."""
    from modules import config

    pair = _pair_scores(incumbent, candidate)
    if pair is None:
        return None
    held, moved, tie, gate_tie = pair
    return held - moved - tie - gate_tie - (MIN_MARGIN if config.TWO_PASS_GATE_STRICT else 0.0)


def margin_over(incumbent, candidate):
    """`_margin`, or None for an unread candidate: how sure a gate's choice is."""
    return None if candidate.distance is None else _margin(incumbent, candidate)


def _pair_scores(incumbent, candidate):
    """`(incumbent's distance, candidate's, the grid's tie band, the gate's)` on their common ranked readings; None when they share none."""
    common = set(incumbent.readings) & set(candidate.readings) & set(RANKING)
    sides = [_only(verdict.readings, common) for verdict in (incumbent, candidate)]
    (held, held_tie), (moved, moved_tie) = (distance(side, incumbent.music) for side in sides)
    if held is None:
        return None
    return held, moved, max(held_tie, moved_tie), _gate_tie(sides, incumbent.music)


def _gate_tie(sides, music):
    """The summed `GATE_TIES` of the readings that charge either side (inside both dead zones a reading decides
    nothing, so its tie must not widen the band); 0 without `two_pass_gate_strict`."""
    from modules import config

    if not config.TWO_PASS_GATE_STRICT:
        return 0.0
    return sum(_charged_tie(key, sides, music) for key in GATE_TIES)


def _charged_tie(key, sides, music):
    """`key`'s tie in distance when it charges either side, else 0."""
    if not any(_charges(side.get(key), key, music) for side in sides):
        return 0.0
    return RANKING[key][3] * GATE_TIES[key] / RANKING[key][2]


def _charges(value, key, music):
    """Whether `value` lies outside `key`'s dead zone (never when unread or unranked)."""
    target, dead_zone = RANKING[key][:2]
    return not _unranked(key, value, music) and abs(value - target) > dead_zone


def ties_over(incumbent, candidates):
    """Names of eligible candidates no worse than `incumbent` outside the common ranking's tie band."""
    return [name for name, candidate in candidates.items() if _eligible(incumbent, candidate) and _inside_tie(incumbent, candidate)]


def _inside_tie(incumbent, candidate):
    """Whether the common ranking reads `candidate` within its tie band of `incumbent` (a win is included). The band is
    the grid's alone: `GATE_TIES` make a win harder and must not let a defect repair excuse a worse reading."""
    pair = _pair_scores(incumbent, candidate)
    return pair is not None and pair[1] - pair[0] <= pair[2]


def provisional_trips(incumbent, candidate):
    """The `move_guards()` keys `candidate` trips on its move alone, when that is its only failure: it passes every
    applicable bound rule and learned veto, no tripped reading is lost or past its bound, and it wins outside the
    ties. Empty otherwise (the gate's refusal stands)."""
    keys = moved_worse(incumbent, candidate) if _readable(incumbent, candidate) else []
    return keys if _move_only(incumbent, candidate, keys) and _wins(incumbent, candidate) else []


def _move_only(incumbent, candidate, keys):
    """Some `keys` tripped, and none by a lost reading or past its bound."""
    return bool(keys) and not any(_bound_trip(incumbent, candidate, key) for key in keys)


def _wins(incumbent, candidate):
    """Whether `candidate` beats `incumbent` outside the ties on their common ranked readings."""
    return (_margin(incumbent, candidate) or 0.0) > 0.0


def _readable(incumbent, candidate):
    """The incumbent was read and the candidate passes the applicable bound and missing-reading rules."""
    return (
        incumbent.distance is not None
        and candidate.distance is not None
        and not bound_trips(incumbent, candidate)
        and not missing_readings(incumbent, candidate)
        and not unread_trips(incumbent, candidate)
    )


def _bound_trip(incumbent, candidate, key):
    """Whether `key` trips by a lost reading or by moving worse and more than max_move past its bound."""
    moved = candidate.readings.get(key)
    if not _finite(moved):
        return True
    worse, max_move, bound = move_guards()[key]
    sign = 1.0 if worse == "up" else -1.0
    worse_by = sign * (float(moved) - float(incumbent.readings[key]))
    return bound is not None and worse_by > _bound_jitter(key) and sign * (float(moved) - bound) > max_move


def still_trips(incumbent, candidate, keys):
    """The `keys` `candidate` still trips against `incumbent` (by move or bound), read on other files."""
    return [key for key in keys if _move_trips(key, incumbent, candidate, move_guards()[key])]
