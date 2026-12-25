"""cathar's physical-damage repair on the defect map's event spans, ahead of APL's chain (`two_pass_cathar_repair_for_apl`).

With the key on, two-pass hands each group of an `auto_pure_linear` render the tape's click, crackle, clip, dropout
and hum events (`strategy["cathar_repair_map"]`, `modules/two_pass_maps.py`), and before APL's own defect repairs, its
surgical notch and its gated physical repair, cathar's declick, decrackle, inpaint, declip and dehum run on those
events only, through the span machinery cathar's own engine uses (`modules/cathar_spans.py`: chunks around each
event, declip's chunks cut on 256-sample multiples at least 1 s from the clipping, each event widened by cathar's
azimuth reach, only the events' own samples spliced back). Each stage keeps its cathar switch (`cathar_enable_*`);
declip runs on the clip events whatever `cathar_declip_mode` says, and never on the whole file. cathar's noise-print
denoise, de-esser, SBR and expander never run here: APL's neural stage, suppressors and polish follow unchanged.

What cathar repaired is not repaired again: the strategy handed on to APL's chain names the repaired click, crackle,
clip and dropout spans (`cathar_repaired_map`). APL's event repair (`two_pass_defect_repair`) leaves the events that
overlap one of them (`unrepaired`); APL's whole-file physical repair runs and then has cathar's samples put back on
them (`protect`), its azimuth moved after that splice, as a whole-file skew; the hum subtraction
(`two_pass_hum_subtract`) loses the hum events cathar dehummed; and APL's tracked hum cancellation (`hum_cancel`) runs
and then has its own input put back on the dehummed spans (`protect_hum`, `cathar_dehummed_map`), so it never treats
them twice. The surgical mains notch still runs there: it is the incumbent's behaviour on every sample, and it reads
what is left of the hum after cathar's dehum, never cathar's samples. Every splice edge of the hybrid is an equal-gain
crossfade of `cathar_spans.FADE_MS` inside the margin each event is widened by, none at the file's start or end
(`cathar_spans.edge_fades`); the event's own samples stay all cathar's. Each stage fails alone (`_attempt`).

Off, without a map, or with no event of these kinds, the input and the strategy come back as they were, so every
output keeps its bytes. Every step streams (`wav_blocks`): a 3-4 h group file is copied blockwise and only the spans
are read and written. The switch enters the stage cache's neural key (it is not on the post-neural allowlist), and
the map reaches it through the strategy.
"""

from pathlib import Path

import soundfile as sf

from . import cathar_spans, config, declip_first, declip_threshold, event_repair, wav_blocks
from .azimuth_shift import shift_map
from .hygiene import atomic_target
from .memory_guard import reraise_unrecoverable
from .stage_names import stage_output
from .utils import log_msg

MAP_KEY = "cathar_repair_map"
REPAIRED_KEY = "cathar_repaired_map"
DEHUMMED_KEY = "cathar_dehummed_map"
HUM_KINDS = frozenset({"hum"})
KINDS = frozenset({"click", "crackle", "clip", "dropout", "hum"})
# The kinds APL's whole-file physical repair would repair again (decrackle, depop, declip, inpaint); hum is the notch's.
PROTECTED_KINDS = event_repair.REPAIR_KINDS
STAGE_FAILURES = (OSError, RuntimeError, ValueError, MemoryError)
LABEL = "Cathar Repair"


def repair_map(strategy):
    """The strategy's cathar repair map (shifted by the azimuth delays, as `event_repair.strategy_map`) when the key is
    on and it lists an event of `KINDS`, else None."""
    if not (config.TWO_PASS_CATHAR_REPAIR_FOR_APL or config.AUTO_CATHAR_REPAIR_FOR_APL) or not isinstance(strategy, dict):
        return None
    defect_map = shift_map(event_repair.load_map(strategy.get(MAP_KEY)), strategy)
    return defect_map if events_of(defect_map, KINDS) else None


def events_of(defect_map, kinds):
    """The map's spanned events whose type is one of `kinds`, in order, less the clicks
    `two_pass_repair_audible_only` leaves alone (`event_repair.skipped_inaudible`)."""
    events = defect_map.get("events") if isinstance(defect_map, dict) else None
    return [event for event in events or () if _wanted(event, kinds)]


def _wanted(event, kinds):
    return event_repair.spanned_of_kind(event, kinds) and not event_repair.skipped_inaudible(event)


def apply_when_needed(source_wav, audio_dir, strategy, total_duration=None):
    """`(wav, strategy)`: the source with cathar's repairs on the map's events and the strategy APL's chain reads next;
    both untouched with the key off, no map, no event, no cathar CLI or a failed stage."""
    defect_map = repair_map(strategy)
    if defect_map is None:
        return source_wav, strategy
    try:
        repaired, kinds = _run(Path(source_wav), Path(audio_dir) / "cathar_repair", defect_map, (strategy, total_duration))
    except STAGE_FAILURES as exc:
        reraise_unrecoverable(exc)
        log_msg(f"    [{LABEL}] Skipped after failure: {exc}", level="WARNING")
        return source_wav, strategy
    if not kinds:
        log_msg(f"    [{LABEL}] No event needed a repair.")
        return source_wav, strategy
    log_msg(f"    [{LABEL}] Repaired the {', '.join(sorted(kinds))} event(s) ahead of APL's chain.")
    return repaired, handed_strategy(strategy, defect_map, kinds)


def _run(source_wav, work_dir, defect_map, context):
    """cathar's five repair stages confined to the map's events, in cathar's order; `(output, kinds repaired)`. A
    failed stage is skipped alone: its kinds are not named, so APL's chain still repairs them (no dehummed spans
    without a dehum that succeeded)."""
    from . import cathar

    cathar._require_cathar_binary()
    work_dir.mkdir(parents=True, exist_ok=True)
    current, kinds = source_wav, set()
    with cathar_spans.active(defect_map, hybrid={"cache_dir": cache_dir(work_dir)}):
        for stage, step in STEPS:
            produced = _attempt(stage, step, current, (work_dir, context))
            if Path(produced) != Path(current):
                kinds.update(cathar_spans.STAGES[stage][0])
                current = Path(produced)
    return current, frozenset(kinds | _declipped_first(context[0]))


def _declipped_first(strategy):
    """The clip kind when cathar's declip already ran on the clip events ahead of the high-passes, else nothing."""
    return set(cathar_spans.STAGES["declip"][0]) if declip_first.done(strategy) else set()


def _attempt(stage, step, current, where):
    """One stage's output, or `current` when it fails, so the other stages keep their repairs (an unrecoverable failure,
    out of memory in a batch child or a vanished work file, still propagates). `where` is `(work_dir, context)`."""
    try:
        return step(current, *where)
    except STAGE_FAILURES as exc:
        reraise_unrecoverable(exc)
        log_msg(f"    [{LABEL}] cathar's {stage} skipped after failure: {exc}", level="WARNING")
        return current


def cache_dir(work_dir):
    """Where the whole-file dehum output is kept: `cathar_dehum` in the nearest `group_*` folder above `work_dir`
    (every render of a group, ear pick, search and presets included, sits under it), else in `work_dir`."""
    for folder in (Path(work_dir), *Path(work_dir).parents):
        if folder.name.startswith("group_"):
            return folder / "cathar_dehum"
    return Path(work_dir) / "cathar_dehum"


def _transient(name):
    """A declick, decrackle or inpaint step: cathar's own, confined by the active map, behind its switch."""

    def step(current, work_dir, context):
        from . import cathar

        if not getattr(config, f"CATHAR_ENABLE_{name.upper()}"):
            return current
        return getattr(cathar, f"_cathar_{name}_step")(current, work_dir, total_duration=context[1])

    return step


def run_declip(current, work_dir, context, threshold=None):
    """cathar's declip on the clip events only, whatever `cathar_declip_mode` says (never on the whole file); not again
    when it already ran ahead of the high-passes (`cathar_declip_first`, `modules/declip_first.py`, which passes the
    measured `threshold`; None reads `cathar_declip_threshold_mode`)."""
    from . import cathar

    if not config.CATHAR_ENABLE_DECLIP or declip_first.done(context[0]):
        return current
    cmd = declip_threshold.declip_command(declip_threshold.declip_threshold() if threshold is None else threshold)
    labels = ("Peak Saturation Declip", "Cathar Declip", context[1])
    runner = declip_threshold.resolving(cathar._run_whole_file)
    return cathar._run_confinable("declip", cmd, current, stage_output(work_dir, "declipped", current), labels, runner)


def _dehum(current, work_dir, context):
    """cathar's dehum on the hum events only, at the scanner's mains family (or cathar's own with `cathar_dehum_freq` 0)."""
    from . import cathar

    centre = cathar._centre_kwargs(cathar._measured_dehum_centre(context[0]))
    freq_arg = cathar._dehum_freq_arg(cathar._resolve_notch_freq(context[0]), cathar._dehum_autodetect(), **centre)
    if not config.CATHAR_ENABLE_DEHUM or freq_arg is None:
        return current
    cmd = ["dehum", "--freq", freq_arg, "--harmonics", str(config.CATHAR_DEHUM_HARMONICS)] + (
        ["--adaptive"] if config.CATHAR_DEHUM_ADAPTIVE else []
    )
    labels = ("Adaptive Mains Buzz Dehum", "Cathar Dehum", context[1])
    return cathar._run_confinable("dehum", cmd, current, stage_output(work_dir, "dehummed", current), labels)


STEPS = (
    ("declick", _transient("declick")),
    ("decrackle", _transient("decrackle")),
    ("inpaint", _transient("inpaint")),
    ("declip", run_declip),
    ("dehum", _dehum),
)


def handed_strategy(strategy, defect_map, kinds):
    """A copy of `strategy` naming the spans cathar repaired (`cathar_repaired_map`, which APL's physical repair
    reads) and, when cathar dehummed, without the defect map's hum events it covered (the hum subtraction's)."""
    handed = dict(strategy)
    handed[REPAIRED_KEY] = {**defect_map, "events": events_of(defect_map, kinds & PROTECTED_KINDS)}
    if "hum" in kinds:
        handed[DEHUMMED_KEY] = {**defect_map, "events": events_of(defect_map, HUM_KINDS)}
    apl_map = event_repair.load_map(strategy.get("defect_map"))
    if apl_map is not None and "hum" in kinds:
        handed["defect_map"] = _without(apl_map, events_of(event_repair.load_map(strategy.get(MAP_KEY)), {"hum"}))
    return handed


def unrepaired(defect_map, strategy):
    """`defect_map` (APL's event repair, in the same shifted timeline) without the events cathar already repaired;
    the map itself when cathar repaired none."""
    repaired = events_of(_repaired(strategy), PROTECTED_KINDS)
    return _without(defect_map, repaired) if repaired and isinstance(defect_map, dict) else defect_map


def _without(apl_map, repaired):
    """`apl_map` without its events that share a type and samples with one of `repaired` (both in the group timeline)."""
    return {**apl_map, "events": [event for event in apl_map["events"] if not _covered(event, repaired)]}


def _covered(event, repaired):
    if not event_repair.spanned(event):
        return False
    return any(other["type"] == event.get("type") and _overlap(other, event) for other in repaired)


def _overlap(other, event):
    """Whether two events share samples and a channel (a `channel` of None is every channel)."""
    if not (other["start"] < event["end"] and event["start"] < other["end"]):
        return False
    first, second = other.get("channel"), event.get("channel")
    return first is None or second is None or first == second


def protects(strategy):
    """Whether APL's physical repair must keep cathar's samples on spans it repaired."""
    return bool(events_of(_repaired(strategy), PROTECTED_KINDS))


def _repaired(strategy, key=REPAIRED_KEY):
    return strategy.get(key) if isinstance(strategy, dict) else None


def protect(produced_wav, reference_wav, strategy, output_dir, which=(REPAIRED_KEY, PROTECTED_KINDS)):
    """`produced_wav` with `reference_wav`'s samples (cathar's repair) put back on the repaired spans and channels.
    `which` is `(strategy key, event kinds)`: cathar's click, crackle, clip and dropout repairs by default.

    Streamed: `produced_wav` is copied blockwise, then only the spans are read from both and written, each edge an
    equal-gain crossfade inside the azimuth margin. `produced_wav` itself when nothing is protected or the stage left
    the audio as it came."""
    key, kinds = which
    repaired = _repaired(strategy, key)
    if not events_of(repaired, kinds) or Path(produced_wav) == Path(reference_wav):
        return produced_wav
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    target = Path(output_dir) / f"{Path(produced_wav).stem}_cathar_kept.wav"
    with atomic_target(target) as partial:
        rate = wav_blocks.copy_float(produced_wav, partial)
        with sf.SoundFile(str(reference_wav)) as reference, sf.SoundFile(str(partial), "r+") as out:
            length = min(out.frames, reference.frames)
            for start, stop, channels in spans(repaired, length, (rate, out.channels), kinds):
                _keep(out, reference, (start, stop), (channels, length))
    stage = "hum cancellation" if key == DEHUMMED_KEY else "physical repair"
    log_msg(f"    [{LABEL}] Kept cathar's repair on its spans after APL's {stage}.")
    return target


def protect_hum(produced_wav, input_wav, strategy, output_dir):
    """`produced_wav` (APL's hum cancellation) with its input put back on the spans cathar dehummed, so the hum there
    is treated once; `produced_wav` itself with no dehummed span."""
    return protect(produced_wav, input_wav, strategy, output_dir, (DEHUMMED_KEY, HUM_KINDS))


def _keep(out, reference, span, where):
    """`reference`'s samples crossfaded in on `span`; `where` is `(channels, length)`, `length` the clamp `spans` used,
    so an edge at the shorter file's end takes no fade as it took no widening."""
    channels, length = where
    fade = cathar_spans.edge_fades(out.samplerate, span, length)
    for start, stop, edges in cathar_spans.splice_parts(span, wav_blocks.BLOCK, fade):
        rows = wav_blocks.read_rows(out, start, stop)
        kept = wav_blocks.read_rows(reference, start, stop)
        rows[:, channels] = cathar_spans.crossfade(rows[:, channels], kept[:, channels], edges)
        wav_blocks.write_rows(out, start, rows)


def spans(repaired, length, shape, kinds=PROTECTED_KINDS):
    """The repaired events of `kinds` as `(start, stop, [channels])` in the audio's samples, widened by cathar's azimuth
    reach (at least the splice fade) as `cathar_spans` widened them before its splice. `shape` is `(rate, channels)`."""
    rate, count = shape
    ratio, pad = rate / float(repaired["sample_rate"]), cathar_spans.hybrid_pad(rate)
    found = []
    for event in events_of(repaired, kinds):
        start, stop = event_repair._scaled(event, ratio, length)
        channels = list(event_repair._channels(event, count))
        if stop > start and channels:
            found.append((max(0, start - pad), min(length, stop + pad), channels))
    return found
