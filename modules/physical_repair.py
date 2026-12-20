"""Physical tape damage repair for the modes that opt in.

`auto_pure_linear` removed noise well and repaired no physical damage at all: clicks,
dropouts, saturation and azimuth skew all survived it. Closing that by running the stages
`cathar` runs was the one approach already known to fail here, because the deterministic
tonal cleanup was adopted that way and measured 6.7-10.7 dB *below* a clean reference.

So each stage was measured on its own against paired fixtures, on the defect it targets and
on material carrying none of it. Four earned their place and three did not:

    defect     stage       sample dB   spectral dB   verdict
    clicks     decrackle       +10.00        +64.35   adopted
    pops       depop            +5.50   (pop spans)   adopted on the calibrated set, see impulse_repair
    dropout    inpaint          -2.00       +115.71   adopted
    clip       declip          +10.03         +0.98   adopted
    azimuth    azimuth         +32.42         +6.50   adopted
    clicks     declick          +1.02         +0.00   rejected, decrackle dominates it
    spikes     repair           -8.26        +68.74   rejected, wrecks undamaged audio
    plosives   deplosive        -0.71         -0.05   rejected, damages undamaged audio

`repair` and `deplosive` are rejected on the controls rather than on their targets: measured
on fixtures carrying no physical damage at all, `repair` scores -15.89 dB and lifts injected
error to -4.68 dB against the programme, and `deplosive` -5.60 and -15.61. Both make clean
material worse, which is the same failure as the tonal cleanup.

Two measurement notes worth keeping, because both inverted a verdict:

- A sample-difference metric ranks `inpaint` *below doing nothing*. Autoregressive gap
  filling restores the right signal but not the same samples, and filling a gap with
  uncorrelated audio of the correct energy scores about 3 dB worse than leaving it silent.
  The spectral reading is the valid one for a stage that reconstructs rather than subtracts.
- Every stage is gated on its own defect because applying them blanket-fashion is harmful,
  not merely wasteful: `decrackle` scores -11.09 dB on material whose only defect is azimuth
  skew.

With `two_pass_defect_repair` on and a defect map in the strategy, the four event stages
(depop, decrackle, declip, inpaint) give way to `modules/event_repair.py`, which repairs each
event of the map alone and leaves every other sample as it came (`repair_at_events`).

`declip` is the one stage with a real runtime cost, and gating is what makes it affordable.
Measured on an 8 s fixture, `decrackle`, `azimuth` and `inpaint` take 0.02-0.03 s between
them while `declip` takes 5.29 s -- roughly 0.66x the audio duration, so it about doubles a
restoration whenever it runs. It only runs on material the clipping detector flags, and
across 25 real captures it flagged none, so the cost lands on genuinely saturated tape and
nowhere else. The hardware-validation fixtures do trigger it, which is why the real-time
factors recorded for those fixtures are a worst case rather than a typical one.
"""

import functools
from pathlib import Path

import numpy as np
import soundfile as sf

from . import cathar_repair_apl, declip_first, event_repair, verified_repair, wav_blocks
from .config import (
    APL_DEPOP_MIN_PROMINENCE_DB,
    APL_DEPOP_THRESHOLD,
    APL_ENABLE_PHYSICAL_REPAIR,
    APL_MUTE_MAX_MS,
    APL_MUTE_MIN_MS,
    APL_MUTE_SILENCE_DB,
)
from .filters import _read_audio_for_analysis
from .memory_guard import reraise_unrecoverable
from .utils import log_msg
from .wav_rf64 import sf_format

# Inter-channel skew worth correcting. Below this the correction moves the image by less
# than the detector's own resolution.
AZIMUTH_MIN_MS = 0.05
# What a stage can fail with without that being the restoration's failure: the CLI absent or
# an output it cannot write (OSError), a Cathar step that reports its own error or an audio
# file the wrapper rejects (RuntimeError), a capture a stage's arithmetic refuses (ValueError),
# a capture the host cannot hold for a stage that works in memory (MemoryError).
STAGE_FAILURES = (OSError, RuntimeError, ValueError, MemoryError)
# Two-pass events (`two_pass_repair_events`): the stage each event kind runs, confined to the event's range, and the
# raised-cosine crossfade at each edge of a spliced range.
EVENT_STAGES = {"clicks": "decrackle", "dropout": "inpaint"}
EVENT_FADE_S = 0.005


def _profile_value(strategy, key, default):
    """Reads one value from a strategy profile, defensively.

    Strategy shapes vary across callers and a missing profile must not decide a stage.
    """
    if not isinstance(strategy, dict):
        return default
    profile = strategy.get("profile")
    if not isinstance(profile, dict):
        return default
    return _typed_like(profile.get(key, default), default)


def _typed_like(value, default):
    """`value` when it is the default's kind of thing, else the default.

    A float setting accepts an int, since a profile may carry 1 for 1.0; a bool is never a
    number here, since True would otherwise read as a one-millisecond skew.
    """
    if isinstance(value, bool) and not isinstance(default, bool):
        return default
    accepted = (int, float) if isinstance(default, float) else type(default)
    return value if isinstance(value, accepted) else default


def _quiet_runs(quiet):
    """Returns the contiguous quiet spans as (start, stop) pairs.

    Found from the mask's boundaries rather than by walking the signal: a tape is millions
    of samples and this runs before every restoration in the mode.
    """
    edges = np.flatnonzero(np.diff(quiet.astype(np.int8)))
    bounds = np.concatenate(([0], edges + 1, [len(quiet)]))
    return [(start, stop) for start, stop in zip(bounds[:-1], bounds[1:]) if quiet[start]]


def _is_dropout(mono, span, limits, guard, loud):
    """Whether one quiet span is a hole punched through running audio.

    Depth and length alone cannot tell a dropout from a speech pause: synthesised speech
    carries genuine digital silence between phrases, and a depth-only test found fourteen of
    them in every clean reference. A dropout is bounded by programme on both sides, where a
    pause is approached and left through a decay -- so what separates them is loud audio
    immediately either side.
    """
    start, stop = span
    minimum, maximum = limits
    if not minimum <= stop - start <= maximum:
        return False
    lead = max(start - guard, 0)
    tail = stop + guard
    before = np.abs(mono[lead:start])
    after = np.abs(mono[stop:tail])
    return bool(before.size and after.size and before.max() > loud and after.max() > loud)


def _analysis_mono(wav_path):
    """Mono samples and rate, or (None, 0) when the audio cannot be measured."""
    samples, rate = _read_audio_for_analysis(wav_path)
    if samples is None or rate <= 0 or len(samples) < rate // 10:
        return None, 0
    return (samples.mean(axis=1) if samples.ndim > 1 else samples), rate


def _count_dropouts(mono, quiet, limits, guard, loud):
    """Counts the quiet runs that qualify as dropouts."""
    return sum(1 for span in _quiet_runs(quiet) if _is_dropout(mono, span, limits, guard, loud))


def _span_limits(rate, min_ms):
    """Sample bounds a quiet run must fall between to be a dropout, plus the edge guard."""
    minimum = max(int(rate * min_ms / 1000.0), 1)
    maximum = max(int(rate * APL_MUTE_MAX_MS / 1000.0), minimum + 1)
    return (minimum, maximum), max(int(rate * 0.01), 1)


def detect_mute_spans(wav_path, silence_db=None, min_ms=None):
    """Counts near-silent spans that look like dropouts rather than pauses.

    Measured about the signal's median rather than zero: a digitiser's DC bias puts a
    dropout at the bias level, not at silence, and on a worn-tape fixture carrying both
    faults every dropout went uncounted until the bias was taken out first.
    """
    mono, rate = _analysis_mono(wav_path)
    if mono is None:
        return 0
    mono = mono - float(np.median(mono))
    depth = APL_MUTE_SILENCE_DB if silence_db is None else silence_db
    reference = float(np.sqrt(np.mean(mono**2))) + 1e-12
    quiet = np.abs(mono) < reference * (10.0 ** (depth / 20.0))
    limits, guard = _span_limits(rate, APL_MUTE_MIN_MS if min_ms is None else min_ms)
    return _count_dropouts(mono, quiet, limits, guard, reference * 0.1)


def _stage_plan(source_wav, strategy):
    """Decides which repair stages this capture actually needs."""
    clicks = bool(_profile_value(strategy, "has_clicks", False))
    return {
        "depop": clicks and APL_DEPOP_THRESHOLD > 0.0,
        "decrackle": clicks,
        # Not again when cathar's declip already ran ahead of the high-passes (`cathar_declip_first`).
        "declip": bool(_profile_value(strategy, "has_clipping", False)) and not declip_first.done(strategy),
        "azimuth": abs(float(_profile_value(strategy, "azimuth_delay_ms", 0.0))) >= AZIMUTH_MIN_MS,
        "inpaint": detect_mute_spans(source_wav) > 0,
    }


def _steps():
    """The adopted stages, imported lazily so the CLI wrapper stays an optional dependency."""
    from . import cathar, impulse_repair

    return {
        "depop": functools.partial(impulse_repair.depop, threshold=APL_DEPOP_THRESHOLD, min_prominence_db=APL_DEPOP_MIN_PROMINENCE_DB),
        "decrackle": cathar._cathar_decrackle_step,
        "declip": cathar._cathar_declip_step,
        "azimuth": cathar._cathar_azimuth_step,
        "inpaint": cathar._cathar_inpaint_step,
    }


def _run_one(step, name, current, output_dir, total_duration):
    """Runs one stage, returning its output or the unchanged input on any failure."""
    try:
        produced = step(current, output_dir, total_duration=total_duration)
    except STAGE_FAILURES as exc:
        reraise_unrecoverable(exc)
        log_msg(f"    [Repair] {name} bypassed: {exc}", level="WARNING")
        return current
    if produced and Path(produced).is_file():
        log_msg(f"    [Repair] {name} applied.")
        return Path(produced)
    return current


def _run_stages(current, output_dir, plan, total_duration):
    """Applies the selected stages in turn, keeping the last good result."""
    steps = _steps()
    for name, wanted in plan.items():
        if wanted:
            current = _run_one(steps[name], name, current, output_dir, total_duration)
    return current


def _plan_summary(plan):
    """Names the stages this capture will run, for the log."""
    return ", ".join(name for name, wanted in plan.items() if wanted)


def _cli_available():
    """Whether the Cathar CLI can run here; a host without it degrades to no repair."""
    from . import cathar

    try:
        cathar._require_cathar_binary()
        return True
    except OSError as exc:
        log_msg(f"    [Repair] Skipped, Cathar CLI unavailable: {exc}")
        return False


def apply_when_needed(source_wav, audio_dir, strategy=None, total_duration=None):
    """Repairs physical tape damage, running only the stages the capture needs.

    Returns the source untouched when nothing is detected, when the stage is switched off,
    or when the Cathar CLI is unavailable, so a host that never provisioned it can still run
    the mode.
    """
    if not APL_ENABLE_PHYSICAL_REPAIR:
        return source_wav
    defect_map = event_repair.active_map(strategy)
    if defect_map is not None:
        return _verified_or_events(source_wav, audio_dir, strategy, total_duration, defect_map)
    if not _cli_available():
        return source_wav
    plan = _stage_plan(Path(source_wav), strategy)
    if cathar_repair_apl.protects(strategy):
        return _around_cathar(source_wav, audio_dir, strategy, total_duration, plan)
    return _whole_file(source_wav, audio_dir, strategy, total_duration, plan)


def _whole_file(source_wav, audio_dir, strategy, total_duration, plan):
    """The gated stages the plan names, then the two-pass event ranges."""
    repaired = _apply_plan(Path(source_wav), audio_dir, plan, total_duration) if any(plan.values()) else source_wav
    return repair_events(repaired, audio_dir, strategy, total_duration, plan)


def _around_cathar(source_wav, audio_dir, strategy, total_duration, plan):
    """The plan with cathar's samples kept on the spans it repaired (`two_pass_cathar_repair_for_apl`): the gated
    stages and the event ranges run, cathar's spans are put back (`cathar_repair_apl.protect`), and azimuth, a
    whole-file skew, runs last on the result so the splice never meets a shifted channel."""
    core = {**plan, "azimuth": False}
    repaired = _apply_plan(Path(source_wav), audio_dir, core, total_duration) if any(core.values()) else source_wav
    repaired = repair_events(repaired, audio_dir, strategy, total_duration, plan)
    output_dir = Path(audio_dir) / "physical_repair"
    output_dir.mkdir(parents=True, exist_ok=True)
    kept = _protected(repaired, source_wav, strategy, output_dir)
    return _run_stages(Path(kept), output_dir, {"azimuth": True}, total_duration) if plan["azimuth"] else kept


def _protected(repaired, source_wav, strategy, output_dir):
    """`cathar_repair_apl.protect`, or the unprotected `repaired` file when the splice fails (an unrecoverable error,
    out of memory in a batch child or a vanished work file, still fails the file)."""
    try:
        return cathar_repair_apl.protect(repaired, source_wav, strategy, output_dir)
    except cathar_repair_apl.STAGE_FAILURES as exc:
        reraise_unrecoverable(exc)
        log_msg(f"    [Repair] Kept APL's repair unprotected after a failed splice: {exc}", level="WARNING")
        return repaired


def _verified_or_events(source_wav, audio_dir, strategy, total_duration, defect_map):
    """Azimuth alone when verified repair already treated the map's events; `repair_at_events` otherwise."""
    if verified_repair.skip_engine_repairs(strategy):
        return _azimuth_only(source_wav, audio_dir, strategy, total_duration)
    return repair_at_events(source_wav, audio_dir, strategy, total_duration, defect_map)


def _azimuth_only(source_wav, audio_dir, strategy, total_duration):
    """Azimuth when the scan asks; `source_wav` otherwise."""
    wants_azimuth = abs(float(_profile_value(strategy, "azimuth_delay_ms", 0.0))) >= AZIMUTH_MIN_MS
    if not wants_azimuth or not _cli_available():
        return source_wav
    output_dir = Path(audio_dir) / "physical_repair"
    output_dir.mkdir(parents=True, exist_ok=True)
    return _run_stages(Path(source_wav), output_dir, {"azimuth": True}, total_duration)


def repair_at_events(source_wav, audio_dir, strategy, total_duration, defect_map):
    """The defect map's events repaired in their own samples (`two_pass_defect_repair`), then azimuth when the scan asks.

    Depop, decrackle, declip and inpaint do not run on the whole file: `modules/event_repair.py` repairs each click,
    crackle, clip and dropout event alone and leaves every other sample as it came. Azimuth is a whole-file skew, not
    an event, so it runs as the plan has it, after the repair (the events count in the source's timeline).
    """
    output_dir = Path(audio_dir) / "physical_repair"
    output_dir.mkdir(parents=True, exist_ok=True)
    repaired = event_repair.repair_file(source_wav, output_dir, cathar_repair_apl.unrepaired(defect_map, strategy), label="Repair")
    wants_azimuth = abs(float(_profile_value(strategy, "azimuth_delay_ms", 0.0))) >= AZIMUTH_MIN_MS
    if not wants_azimuth or not _cli_available():
        return repaired
    return _run_stages(Path(repaired), output_dir, {"azimuth": True}, total_duration)


def _apply_plan(source_wav, audio_dir, plan, total_duration):
    output_dir = Path(audio_dir) / "physical_repair"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_msg(f"    [Repair] Damage detected: {_plan_summary(plan)}.")
    return _run_stages(source_wav, output_dir, plan, total_duration)


def event_ranges(strategy, kind):
    """The `(start_s, stop_s)` of the two-pass events of `kind` in `strategy["repair_events"]`."""
    events = strategy.get("repair_events") if isinstance(strategy, dict) else None
    return [(float(e["start_s"]), float(e["stop_s"])) for e in events or () if _is_range_of(e, kind)]


def _is_range_of(event, kind):
    return event.get("kind") == kind and event["stop_s"] > event["start_s"]


def _pending_stages(strategy, plan):
    """The `(kind, stage)` pairs with events whose stage the file-level plan did not run."""
    return [(kind, stage) for kind, stage in EVENT_STAGES.items() if event_ranges(strategy, kind) and not plan.get(stage)]


def _edge_fade(count):
    return 0.5 - 0.5 * np.cos(np.pi * (np.arange(count) + 0.5) / count)


def splice_ranges(base, repaired, ranges, rate):
    """`base` with `repaired`'s samples inside each range, crossfaded over `EVENT_FADE_S` at both edges.

    An edge clamped to the file's start or end has no base audio to fade from, so it takes the repair whole: an event at
    the first or last sample is repaired fully there. `base` and `repaired` must have the same channels.
    """
    if np.shape(base)[1:] != np.shape(repaired)[1:]:
        raise ValueError(f"splice: channel layouts differ ({np.shape(base)[1:]} and {np.shape(repaired)[1:]})")
    out = np.array(base, dtype=np.float32, copy=True)
    for lo, hi, weight in _splice_windows(ranges, rate, min(len(base), len(repaired))):
        weight = weight.reshape((-1,) + (1,) * (out.ndim - 1))
        out[slice(lo, hi)] = out[slice(lo, hi)] * (1.0 - weight) + repaired[slice(lo, hi)] * weight
    return out


def _splice_windows(ranges, rate, length):
    """Each range's `(lo, hi, weight)` in samples, its fades included and clamped to `length`; empty ranges left out."""
    fade = max(int(EVENT_FADE_S * rate), 1)
    windows = []
    for start_s, stop_s in ranges:
        want_lo, want_hi = int(start_s * rate) - fade, int(np.ceil(stop_s * rate)) + fade
        lo, hi = max(want_lo, 0), min(want_hi, length)
        if hi > lo:
            windows.append((lo, hi, _splice_weight(hi - lo, fade, (want_lo >= 0, want_hi <= length))))
    return windows


def splice_files(base_wav, repaired_wav, ranges, target):
    """`splice_ranges` from file to file, `wav_blocks.BLOCK` frames at a time: only the ranges are read from the repair.

    Writes the bytes `sf.write(target, splice_ranges(base, repaired, ranges, rate), rate, subtype="FLOAT")` would, holding
    one block of the base and one range of the repair, never a whole tape. The two files must share rate and channels.
    """
    with sf.SoundFile(str(base_wav)) as base, sf.SoundFile(str(repaired_wav)) as repaired:
        if (base.samplerate, base.channels) != (repaired.samplerate, repaired.channels):
            raise ValueError(f"splice: {repaired_wav} is not at {base_wav}'s rate and channel count")
        windows = _splice_windows(ranges, base.samplerate, min(base.frames, repaired.frames))
        with sf.SoundFile(
            str(target), "w", base.samplerate, base.channels, "FLOAT", format=sf_format(base.frames, base.channels)
        ) as writer:
            for first in range(0, base.frames, wav_blocks.BLOCK):
                block = wav_blocks.read_rows(base, first, min(base.frames, first + wav_blocks.BLOCK))
                writer.write(_spliced_block(block, first, repaired, windows))
    return target


def _spliced_block(block, first, repaired, windows):
    """One base block from frame `first` with every window that reaches it spliced in, in the windows' order."""
    last = first + len(block)
    for lo, hi, weight in windows:
        a, b = max(lo, first), min(hi, last)
        if a < b:
            part, rows = weight[slice(a - lo, b - lo)].reshape(-1, 1), slice(a - first, b - first)
            block[rows] = block[rows] * (1.0 - part) + wav_blocks.read_rows(repaired, a, b) * part
    return block


def _splice_weight(count, fade, ramped):
    """The repair's weight over `count` samples, ramped over `fade` at each edge `ramped` = `(head, tail)` names."""
    weight = np.ones(count, dtype=np.float32)
    edge = min(fade, count // 2)
    if not edge:
        return weight
    ramp = _edge_fade(edge).astype(np.float32)
    if ramped[0]:
        weight[slice(0, edge)] = ramp
    if ramped[1]:
        weight[slice(count - edge, count)] = ramp[::-1]
    return weight


def _confined(step, name, current, output_dir, ranges, total_duration):
    """Runs `step` on the whole file and keeps its output only inside `ranges`.

    The stage runs on the whole file because neither event stage is shown local for every tape: cathar's decrackle
    matched the whole file's samples on chunks cut 0.25 s from an event on one excerpt (`cathar_spans`), and inpaint run
    without a named span finds its own gaps. The splice streams (`splice_files`), so the step holds no copy of the tape.
    """
    produced = _run_one(step, name, current, output_dir, total_duration)
    if produced == current:
        return current
    target = splice_files(current, produced, ranges, Path(output_dir) / f"events_{name}.wav")
    log_msg(f"    [Repair] {name} kept inside {len(ranges)} two-pass event range(s).")
    return target


def repair_events(source_wav, audio_dir, strategy=None, total_duration=None, plan=None):
    """Repairs the two-pass events the file-level plan did not cover, each stage confined to its events' ranges.

    A click burst runs decrackle inside its range even when the file reads click-free; a dropout is inpainted only inside
    its range. A stage the plan already ran on the whole file is not run again. Returns `source_wav` unchanged when no
    event is pending (the default: `two_pass_repair_events` off hands no events).
    """
    pending = _pending_stages(strategy, plan or {})
    if not pending:
        return source_wav
    current = Path(source_wav)
    output_dir = Path(audio_dir) / "physical_repair" / "events"
    output_dir.mkdir(parents=True, exist_ok=True)
    steps = _steps()
    for kind, stage in pending:
        current = _confined(steps[stage], stage, current, output_dir, event_ranges(strategy, kind), total_duration)
    return current
