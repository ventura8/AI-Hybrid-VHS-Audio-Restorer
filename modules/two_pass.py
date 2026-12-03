"""Two-pass restoration (v1.5.0): pass 1 maps the tape, pass 2 renders each group of alike scenes on its own.

Pass 1 (`vhs_analysis`, `vhs_segments`) reads the whole `original.wav` with the AI human ear's
source readings and cuts it into scenes where the VHS noise, the damage or the programme
changes. Scenes that share a noise cluster, a route (speech, music, ...) and a damage profile
form a group. Pass 2 renders each group as one file:

1. the group's scenes, each with `two_pass_pad_s` of real audio on either side, joined;
2. the scanner (`auto_scanner.scan_and_decide_restoration_strategy`) on that file: its
   pre-conditioning, its models, its music profile and, in `auto`, its engine, all read on the
   group's own audio rather than on four minutes of the whole tape;
3. in `auto` with `two_pass_engine_ear_pick`, both engines render the group and the ear
   (`modules/ear/judge.py`) keeps one: the rule's pick unless the other passes every v4 guard
   and wins outside the ties; `two_pass_rule_damage_cathar` sends a crackly or clipped group
   to cathar;
4. the chosen engine's own chain after pre-conditioning (`restore_step` of the mode).

The renders are cut back to their scenes and joined with a raised-cosine crossfade of
`two_pass_crossfade_s` at each seam (inside the padding, so both sides are real renders of the
same audio), then synchronised and muxed once, as the single pass does. A tape that reads as
one scene returns False here and runs the single pass unchanged, byte for byte.

The single pass is the incumbent (2026-12-01: the ear read v1.5.0's two-pass worse than it on
three Tata tapes, SOTI's pause hiss tail +3.9 dB, Gaudeamus5's pump +13.3, Vaccin's hiss under
the programme +0.8). It is rendered once on the whole tape, cut at each group's pieces, and a
group keeps that span unless a render of its own passes every guard, moves no reading of
`judge.MOVE_GUARDS` past its `max_move` against it, and wins outside the ties
(`judge.prefer_over`). When every group keeps it, the incumbent render is muxed as it is. In auto the incumbent runs the engine
with the whole tape's AUTO strategy, as `processing._process_auto_mode` does. APL's music stem path
(`apl_music_stem_path`, off by default) is not used inside two-pass: `render` runs the mode's `restore_step`.

`two_pass_model_switch` and `two_pass_region_select` (both off) add candidates to the same gate and join a kept one
through the gain-domain blend (`modules/two_pass_switch.py`, `modules/region_blend.py`).
"""

import copy
import hashlib
import json
import shutil
import sys
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from . import config as cfg
from . import (
    two_pass_cluster,
    two_pass_concurrency,
    two_pass_search,
    two_pass_switch,
    two_pass_whole_gate,
    vhs_analysis,
    vhs_segments,
    wow_correct,
)
from .gate_text import gate_text, verdict_text
from .log_context import log_prefix
from .two_pass_maps import group_defect_map as _group_defect_map
from .two_pass_maps import pad_bounds as _pad_bounds
from .two_pass_maps import write_defect_map, write_timeline
from .two_pass_stamps import _plain, config_digest, fingerprint, fresh_dir

# Each `@timed` step logs its elapsed time and `@timed_run` logs the run's totals per step (`two_pass_timing`):
# logging only, no audio or verdict reads them. `run` also starts and ends with the ear's memos cleared (`judge_memo`).
from .two_pass_timing import timed, timed_run
from .utils import log_msg

APL, CATHAR, AUTO = "auto_pure_linear", "cathar", "auto"
INCUMBENT = "incumbent"
MODES = (AUTO, APL, CATHAR)
BLOCK = 1 << 18
LEVEL_FRAME = 1024
LOUD_PERCENTILE = 70.0
MAX_GAIN_DB = 12.0
SILENT_DB = -90.0
# The pre-conditioned audio each render folder's chain ran on (the whole tape's, for the switch's tape prints).
PRECONDITIONED = {}


@dataclass
class Group:
    """Alike scenes rendered as one file, and how the file maps back onto the tape."""

    key: tuple
    scenes: list
    pieces: list = field(default_factory=list)
    engine: str = APL
    renders: dict = field(default_factory=dict)
    strategies: dict = field(default_factory=dict)
    gain: float = 1.0
    events: list = field(default_factory=list)
    defect_map: dict = None
    source: Path = None
    pending: bool = False
    number: int = 0

    def seconds(self, rate):
        """The group's scene time (padding excluded)."""
        return sum(scene.stop - scene.start for scene in self.scenes) / float(rate)


def wanted(mode):
    """Whether the two-pass flow applies to `mode`."""
    return cfg.TWO_PASS_ENABLE and mode in MODES


def group_scenes(scenes):
    """Groups of scenes sharing a noise cluster, a route and a damage profile, in order of first appearance."""
    groups = {}
    for scene in scenes:
        key = (scene.cluster, scene.route, bool(scene.damage.get("crackle")), bool(scene.damage.get("clipped")))
        groups.setdefault(key, Group(key, [])).scenes.append(scene)
    return list(groups.values())


def write_group_source(original, group, folder, pad):
    """The group's padded scenes joined into `folder/source.wav`; records each piece's `(lo, hi, offset)`."""
    path = folder / "source.wav"
    info = sf.info(str(original))
    group.pieces, offset = [], 0
    with sf.SoundFile(str(original)) as reader, sf.SoundFile(str(path), "w", info.samplerate, info.channels, "FLOAT") as writer:
        for scene in group.scenes:
            lo, hi = _pad_bounds(scene, pad, info.frames)
            reader.seek(lo)
            writer.write(reader.read(hi - lo, dtype="float32", always_2d=True))
            group.pieces.append((lo, hi, offset))
            offset += hi - lo
    return path


def group_events(events, group, rate):
    """Pass 1's events (tape samples at `rate`) in the group file's own timeline, in seconds.

    An event is clipped to each padded piece it overlaps, so one that falls in two pieces' padding is listed in both.
    Returns `[{"kind", "start_s", "stop_s"}]`, the form `physical_repair` reads from `strategy["repair_events"]`.
    """
    mapped = []
    for lo, hi, offset in group.pieces:
        for event in events:
            start, stop = max(event["start"], lo), min(event["stop"], hi)
            if stop > start:
                mapped.append(
                    {"kind": event["kind"], "start_s": (offset + start - lo) / float(rate), "stop_s": (offset + stop - lo) / float(rate)}
                )
    return sorted(mapped, key=lambda event: event["start_s"])


_SCAN_MEMO = {}


def _scanned(group, source, engine):
    """The scanner's strategy for the group, carrying the group's events when `two_pass_repair_events` is on.

    The scan is memoized per (source sha256, engine) within one run (`run` clears it), so the own render, the other
    engine's and the presets share one scanner call; each caller gets its own deep copy, equal to a fresh scan's.
    """
    strategy = _memo_scan(source, engine)
    if group.events and isinstance(strategy, dict):
        strategy["repair_events"] = list(group.events)
    if group.defect_map and isinstance(strategy, dict):
        strategy["defect_map"] = group.defect_map
    return strategy


def file_sha256(path):
    """The sha256 of `path`'s bytes, streamed."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _memo_scan(source, engine):
    """`_scan(source, engine)`, once per (content, engine) in this run; a deep copy, so a caller's edits stay its own."""
    if not Path(source).is_file():
        return _scan(source, engine)
    key = (file_sha256(source), engine)
    if key not in _SCAN_MEMO:
        _SCAN_MEMO[key] = _scan(source, engine)
    return copy.deepcopy(_SCAN_MEMO[key])


def _mode(engine):
    from .modes.registry import get_mode_instance

    return get_mode_instance(engine)


def _scan(source, engine):
    from .auto_scanner import scan_and_decide_restoration_strategy

    return scan_and_decide_restoration_strategy(source, executed_mode=None if engine == AUTO else engine)


def render(source, folder, engine, strategy, duration=None):
    """The engine's chain (pre-conditioning, then its restore step) on `source`; returns the restored WAV.

    `duration` is the `total_duration` the chain runs with (the source's own length when None); the incumbent takes the
    single pass's, the video's, so it is that pass exactly where duration decides (cathar's noise-print length).
    A render queued on the cathar worker (`two_pass_concurrent_cathar`) is taken from it instead.
    """
    queued = two_pass_concurrency.take(folder, engine)
    rendered = queued.result() if queued is not None else two_pass_concurrency.DEFERRED
    if rendered is two_pass_concurrency.DEFERRED:
        return _render_now(source, folder, engine, strategy, duration)
    return rendered


def _render_now(source, folder, engine, strategy, duration=None):
    """`render` in this thread."""
    from . import processing

    if duration is None:
        duration = sf.info(str(source)).duration
    engine_dir = folder / engine
    engine_dir.mkdir(parents=True, exist_ok=True)
    clean, strategy = processing._resolve_preconditioned_audio(engine_dir, source, duration, engine, strategy)
    PRECONDITIONED[str(Path(folder))] = clean
    step, dir_name = _mode(engine).restore_step(strategy)
    out_dir = engine_dir / dir_name
    out_dir.mkdir(exist_ok=True)
    return Path(step(clean, out_dir, total_duration=duration))


def rule_engine(mode, group, tape_engine):
    """The engine the rules give `group`: the mode's own, or in auto the whole tape's (the single pass's pick).

    The scanner's engine rule was set on whole files: on a group's own audio it sent speech to cathar (Vaccin's 329 s
    of interview, 2026-12-01), where the ear read more hiss in the pauses. A group leaves the tape's engine only when
    the ear prefers the other one outside the ties (`two_pass_engine_ear_pick`).
    """
    if mode != AUTO:
        return mode
    if not cfg.TWO_PASS_ENGINE_PER_SCENE:
        return None
    return _auto_engine(group, tape_engine)


def _auto_engine(group, tape_engine):
    """In auto, cathar on a damaged group when the rule asks for it, else the tape's engine when it is one of two-pass."""
    damaged = group.key[2] or group.key[3]
    if cfg.TWO_PASS_RULE_DAMAGE_CATHAR and damaged:
        return CATHAR
    return tape_engine if tape_engine in (APL, CATHAR) else None


def _ear_pick(group, source, folder, default):
    """Both engines on the group; the ear keeps one (`judge.prefer`)."""
    from .ear import judge

    verdicts = {}
    for engine in (APL, CATHAR):
        if engine not in group.renders:
            strategy = group.strategies.get(engine) or _scanned(group, source, engine)
            group.strategies[engine] = strategy
            group.renders[engine] = render(source, folder, engine, strategy)
        verdicts[engine] = judge.judge(source, group.renders[engine])
    choice = judge.prefer(verdicts, default)
    _warn_unread(verdicts, default)
    log_msg(f"    [Two-pass] Ear pick: {choice} (rule {default}; " + ", ".join(verdict_text(e, v) for e, v in verdicts.items()) + ")")
    return choice


def _warn_unread(verdicts, default):
    """A WARNING when the ear read no render, so a pick that did nothing is not silent."""
    if all(verdict.distance is None for verdict in verdicts.values()):
        log_msg(f"    [Two-pass] WARNING: the ear read neither render; keeping the rule's {default}.", level="WARNING")


@timed("group engine renders")
def _decide(mode, group, source, folder, rate, tape_engine=None, skip_own=False):
    """Sets the group's engine, renders it with the group's own scan, and matches its level to the group's source.

    With `skip_own` (an incumbent and `two_pass_engine_candidate` off) a group whose engine is the tape's own is not
    rendered with it: the incumbent span stands for that render, and the gate weighs it against the other engine
    (rendered where the ear pick asks for it) and the presets. `group.engine` then names the tape's engine with no
    render until the gate sets the choice.
    """
    engine = rule_engine(mode, group, tape_engine)
    if engine is None:
        return False
    group.strategies[engine] = group.strategies.get(engine) or _scanned(group, source, engine)
    if skip_own and engine == tape_engine:
        _render_other(mode, group, (source, folder, rate), engine)
        group.engine = engine
    else:
        _render_own(mode, group, (source, folder, rate), engine)
    return True


def _render_own(mode, group, where, engine):
    """The ear pick where it applies, the chosen engine's render and its level gain; `where` is `(source, folder,
    rate)`."""
    source, folder, rate = where
    if _wants_ear_pick(mode, group, rate):
        engine = _ear_pick(group, source, folder, engine)
    group.engine = engine
    if engine not in group.renders:
        group.renders[engine] = render(source, folder, engine, group.strategies[engine])
    group.gain = level_gain(source, group.renders[engine])


def _render_other(mode, group, where, engine):
    """The engine that is not `engine`, rendered with its own scan where the ear pick asks for it;
    `where` is `(source, folder, rate)`."""
    source, folder, rate = where
    if not _wants_ear_pick(mode, group, rate):
        return
    other = CATHAR if engine == APL else APL
    group.strategies[other] = group.strategies.get(other) or _scanned(group, source, other)
    group.renders[other] = render(source, folder, other, group.strategies[other])


def loud_level_db(path):
    """The mean-square level (dB) of the loud frames (>= p70 of 1024-sample frame power) of `path`'s mono mix, streamed."""
    powers = []
    with sf.SoundFile(str(path)) as handle:
        for block in handle.blocks(blocksize=LEVEL_FRAME * 256, dtype="float32", always_2d=True):
            mono = block.mean(axis=1)
            count = len(mono) // LEVEL_FRAME
            powers.append(np.mean(mono[: count * LEVEL_FRAME].reshape(count, LEVEL_FRAME).astype(np.float64) ** 2, axis=1))
    power = np.concatenate(powers) if powers else np.zeros(0)
    if not len(power):
        return None
    loud = power[power >= np.percentile(power, LOUD_PERCENTILE)]
    return float(10.0 * np.log10(np.mean(loud) + 1e-20))


def level_gain(source, restored):
    """The amplitude gain that puts `restored`'s loud frames at `source`'s level (1 when either is unreadable).

    `source` is the level reference: the group's source without an incumbent, the incumbent's span with one (`gate`).

    Each engine (and its neural stage's own normalisation) leaves a group at its own level; the single pass has one
    level for the tape, so the groups are each brought to their source's before the seams are joined (the ear read
    the level ride 1.6-2.6 LU up on the Tata tapes without it, 2026-12-01).
    """
    source_db, restored_db = loud_level_db(source), loud_level_db(restored)
    if source_db is None or restored_db is None or restored_db < SILENT_DB:
        return 1.0
    gain_db = float(np.clip(source_db - restored_db, -MAX_GAIN_DB, MAX_GAIN_DB))
    return float(10.0 ** (gain_db / 20.0))


def _wants_ear_pick(mode, group, rate):
    """True when auto lets the ear choose the engine of a group this long."""
    return mode == AUTO and cfg.TWO_PASS_ENGINE_EAR_PICK and group.seconds(rate) >= cfg.TWO_PASS_EAR_PICK_MIN_S


def _render_rate(groups):
    """The stitch's rate: group 0's render's (each group is read through its own rate and resampled to it)."""
    return sf.info(str(groups[0].renders[groups[0].engine])).samplerate


def _piece_of(group, scene):
    index = group.scenes.index(scene)
    return group.pieces[index]


def _read_span(group, scene, start, stop, rate_in, rate_out):
    """Tape samples `[start, stop)` (at `rate_in`) of `scene`'s render, at `rate_out`, as `(n, channels)`.

    The positions are mapped through the render's own rate (a kept span is the incumbent's cut, at the incumbent's
    rate). When the render's rate is not `rate_out`, the span is read with a margin on both sides on the whole render's
    resampling grid and trimmed, so consecutive blocks and seams equal one resample of the whole render (resampling
    each block alone put the filter's edge transients, clicks, at every block boundary).
    """
    lo, _hi, offset = _piece_of(group, scene)
    first = _render_pos(offset - lo, start, rate_in, rate_out)
    count = _render_pos(offset - lo, stop, rate_in, rate_out) - first
    with sf.SoundFile(str(group.renders[group.engine])) as handle:
        data = _resampled_read(handle, first, count, rate_out)
    return data * np.float32(group.gain)


def _resampled_read(handle, first, count, rate_out):
    """`count` samples from `first` of `handle`'s render resampled (as a whole) to `rate_out`, zero past its ends."""
    own = handle.samplerate
    if own == rate_out:
        return _read_at(handle, first, count)
    common = gcd(own, rate_out)
    up, down = rate_out // common, own // common
    margin = _margin_periods(up, down)
    base = first // up - margin
    native = _read_at(handle, base * down, (first + count) * down // up + 1 + margin * down - base * down)
    skip = first - base * up
    return _fit(resample_poly(native, up, down, axis=0, padtype="line").astype(np.float32)[skip:], count)


def _margin_periods(up, down):
    """Whole resampling periods (`down` native samples each) covering twice `resample_poly`'s filter half-length."""
    half_native = 10 * max(up, down) / up
    return int(np.ceil(2 * half_native / down)) + 1


def _fit(data, count):
    """`data` cut or zero-padded to `count` frames."""
    return np.pad(data[:count], ((0, max(0, count - len(data))), (0, 0)))


def _render_pos(shift, tape, rate_in, rate_out):
    """The render sample of tape sample `tape` in a piece `shift` samples from the render's start: whole spans and
    their blocks round the same positions, so blocks never drift when the render's rate is not the tape's."""
    return int(round((shift + tape) * rate_out / rate_in))


def _as_channels(data, channels):
    if data.shape[1] == channels:
        return data
    return np.repeat(data.mean(axis=1, keepdims=True), channels, axis=1)


def _fade(count):
    """The raised-cosine weights `(outgoing, incoming)` over `count` samples; they sum to one."""
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(count) + 0.5) / max(count, 1))
    return (1.0 - ramp)[:, None], ramp[:, None]


def correlation(out_part, in_part):
    """The two renders' normalised correlation over the crossfade window, clipped to [0, 1]; 1 when either is silent."""
    energy = float(np.sum(out_part * out_part)) * float(np.sum(in_part * in_part))
    if energy <= 0.0:
        return 1.0
    return min(1.0, max(0.0, float(np.sum(out_part * in_part)) / np.sqrt(energy)))


def adaptive_fade(count, r):
    """The raised-cosine weights scaled so the blend's expected power stays constant for renders correlated `r`.

    With weights a and b and equal-power sides, the blend's power is a^2 + b^2 + 2rab; dividing both by its root keeps
    it at one. At r = 1 the weights sum to one (`_fade`, unchanged); at r = 0 they are the equal-power fade, which lifts
    the middle 3 dB where the amplitude fade dips uncorrelated hiss by as much.
    """
    fade_out, fade_in = _fade(count)
    return _scaled(fade_out, fade_in, r)


def _scaled(fade_out, fade_in, r):
    gain = 1.0 / np.sqrt(fade_out**2 + fade_in**2 + 2.0 * r * fade_out * fade_in)
    return fade_out * gain, fade_in * gain


def _blend(out_part, in_part):
    """The crossfade of two equal-length parts: `two_pass_seam_fade` `linear` (amplitude) or `adaptive`."""
    count = len(out_part)
    if cfg.TWO_PASS_SEAM_FADE == "adaptive":
        fade_out, fade_in = adaptive_fade(count, correlation(out_part, in_part))
    else:
        fade_out, fade_in = _fade(count)
    return out_part * fade_out + in_part * fade_in


@dataclass
class Plan:
    """The ordered scenes, the group each belongs to, the tape's rate and the render rate."""

    scenes: list
    stops: list
    owner: dict
    rate_in: int
    rate_out: int
    channels: int


def _half_fade(plan, index, pad):
    """Half the crossfade at the seam before scene `index`, in tape samples (no wider than the scenes or the padding)."""
    if index == 0:
        return 0
    want = int(cfg.TWO_PASS_CROSSFADE_S * plan.rate_in / 2)
    before, after = plan.scenes[index - 1].start, plan.scenes[index].start
    return max(0, min(want, pad, (plan.stops[index - 1] - before) // 2, (plan.stops[index] - after) // 2))


def _write_scene(writer, plan, index, pad):
    """Scene `index` without its fades, then the crossfade into the next scene."""
    scene = plan.scenes[index]
    head = _half_fade(plan, index, pad)
    tail = _half_fade(plan, index + 1, pad) if index + 1 < len(plan.scenes) else 0
    stop = plan.stops[index]
    _copy(writer, plan, scene, scene.start + head, stop - tail)
    if tail:
        nxt = plan.scenes[index + 1]
        out_part = _span(plan, scene, stop - tail, stop + tail)
        in_part = _span(plan, nxt, nxt.start - tail, nxt.start + tail)
        count = min(len(out_part), len(in_part))
        writer.write(_blend(out_part[:count], in_part[:count]))


def _span(plan, scene, start, stop):
    return _as_channels(_read_span(plan.owner[id(scene)], scene, start, stop, plan.rate_in, plan.rate_out), plan.channels)


def _copy(writer, plan, scene, start, stop):
    for block_start in range(start, stop, BLOCK):
        writer.write(_span(plan, scene, block_start, min(stop, block_start + BLOCK)))


def stitch(groups, rate_in, total, out_path, pad):
    """The scenes' renders joined in tape order, crossfaded at each seam; the last scene runs to the tape's end."""
    scenes = _ordered_scenes(groups)
    stops = [scene.stop for scene in scenes[:-1]] + [total]
    plan = Plan(scenes, stops, _owners(groups), rate_in, _render_rate(groups), _render_channels(groups))
    rate_out, channels = plan.rate_out, plan.channels
    with sf.SoundFile(str(out_path), "w", rate_out, channels, "FLOAT") as writer:
        for index in range(len(scenes)):
            _write_scene(writer, plan, index, pad)
    return out_path


def _ordered_scenes(groups):
    """Every group's scenes in tape order."""
    return sorted((scene for group in groups for scene in group.scenes), key=lambda scene: scene.start)


def _owners(groups):
    """The group of each scene, keyed by the scene's id."""
    return {id(scene): group for group in groups for scene in group.scenes}


def _render_channels(groups):
    """The widest channel count among the groups' renders."""
    return max(sf.info(str(group.renders[group.engine])).channels for group in groups)


def _sync_method(groups):
    methods = {group.strategies.get(group.engine, {}).get("sync_method") for group in groups}
    return "dtw" if "dtw" in methods else next(iter(methods - {None}), None)


def _log_scenes(segmentation, rate):
    for index, scene in enumerate(segmentation.scenes):
        start, stop = scene.seconds(rate)
        log_msg(f"    [Two-pass] Scene {index + 1}: {start:8.1f}-{stop:8.1f} s {scene.reason:9s} cluster {scene.cluster} {scene.route}")


@timed("pass 1")
def _segmentation(original, work_dir):
    analysis = vhs_analysis.analyse(original, work_dir, cfg.TWO_PASS_HOP_MS / 1000.0)
    segmentation = vhs_segments.segment(analysis, vhs_segments.MIN_SCENE_S, cfg.TWO_PASS_EVENT_MAX_S)
    (Path(work_dir) / "vhs_segments.json").write_text(segmentation.to_json(), encoding="utf-8")
    write_defect_map(original, work_dir, analysis)
    return segmentation


def _group_stamp(group, pad, tape, events):
    """The fingerprint of a group's render inputs: its scenes, the padding, its key, `tape`, the events it repairs and
    the configuration."""
    bounds = [(scene.start, scene.stop) for scene in group.scenes]
    repaired = list(events) if cfg.TWO_PASS_REPAIR_EVENTS else []
    extra = [group.defect_map] if group.defect_map else []
    return fingerprint(bounds, pad, list(group.key), list(tape), repaired, config_digest(), *extra)


def _strategy_of(incumbent):
    """The incumbent's strategy (None without one)."""
    return incumbent.strategy if incumbent else None


def _render_groups(mode, groups, original, folder, rate, events=(), tape_engine=None, incumbent=None):
    pad = two_pass_switch.pad_samples(rate)
    if tape_engine is None:
        tape_engine = _tape_engine(mode, original)
    where = (original, folder, rate, pad, (mode, tape_engine, _strategy_of(incumbent)), events)
    with two_pass_concurrency.worker() as worker:
        sources = _queue_cathar(worker, mode, groups, where, incumbent)
        if not all(_decide_group(mode, index, group, where, (sources, tape_engine, incumbent)) for index, group in enumerate(groups)):
            two_pass_concurrency.abort_active()
            return False
    _gate_short(groups, original, incumbent, rate)
    _log_groups(groups, rate)
    return True


def _decide_group(mode, index, group, where, tape):
    """Group `index` prepared (or taken from the queued `sources`), decided and gated, in order; `tape` is
    `(sources, tape_engine, incumbent)`. With a worker its log lines carry `[G<n>]`."""
    sources, tape_engine, incumbent = tape
    source = sources[index] if sources else _prepare_group(index, group, where)
    with log_prefix(two_pass_concurrency.group_label(index) if sources else ""):
        return _decide_and_gate(mode, group, source, source.parent, where[2], (tape_engine, incumbent))


def _prepare_group(index, group, where):
    """Group `index`'s folder (fresh for its inputs) and padded source file; returns the source.
    `where` is `(original, folder, rate, pad, tape, events)`."""
    original, folder, rate, pad, tape, events = where
    group.defect_map = _group_defect_map(folder, original, group, (rate, pad))
    group_dir = fresh_dir(folder / f"group_{index:02d}", _group_stamp(group, pad, tape, events))
    group.number = index + 1
    source = write_group_source(original, group, group_dir, pad)
    write_timeline(folder, group_dir, group.pieces)
    if cfg.TWO_PASS_REPAIR_EVENTS:
        group.events = group_events(events, group, rate)
    return source


def _queue_cathar(worker, mode, groups, where, incumbent):
    """With a worker, every group prepared and each cathar render the serial flow asks for queued on it, in group
    order (`modules/two_pass_concurrency.py`); returns the sources (None without a worker)."""
    if worker is None:
        return None
    sources = [_prepare_group(index, group, where) for index, group in enumerate(groups)]
    for index, (group, source) in enumerate(zip(groups, sources)):
        if _wants_cathar(mode, group, where[2], (where[4][1], incumbent)):
            _queue_group_cathar(worker, (index, mode), group, source)
    return sources


def _wants_cathar(mode, group, rate, tape):
    """Whether `_decide` renders cathar for `group`; `tape` is `(tape_engine, incumbent)`."""
    tape_engine, incumbent = tape
    engine = rule_engine(mode, group, tape_engine)
    skip_case = incumbent is not None and not cfg.TWO_PASS_ENGINE_CANDIDATE and engine == tape_engine
    return two_pass_concurrency.wants_cathar(engine, skip_case, _wants_ear_pick(mode, group, rate), CATHAR)


def _queue_group_cathar(worker, place, group, source):
    """The group's cathar scan (kept for `_decide`) and its render queued on `worker`, started only while the RAM a
    concurrent render needs (`batch_jobs.concurrent_render_ram_gb`, the group file's length) is free; `place` is
    `(index, mode)`."""
    from . import batch_jobs

    index, mode = place
    strategy = group.strategies.get(CATHAR) or _scanned(group, source, CATHAR)
    group.strategies[CATHAR] = strategy
    folder = source.parent
    label = two_pass_concurrency.group_label(index, CATHAR)
    need = batch_jobs.concurrent_render_ram_gb(mode, sf.info(str(source)).duration)
    worker.submit(two_pass_concurrency.render_key(folder, CATHAR), label, lambda: _render_now(source, folder, CATHAR, strategy), need)


def _log_groups(groups, rate):
    for index, group in enumerate(groups):
        log_msg(f"    [Two-pass] Group {index + 1} ({len(group.scenes)} scene(s), {group.seconds(rate):.0f} s): {group.engine}")


@timed("cluster gates")
def _gate_short(groups, original, incumbent, rate):
    """The short groups left pending, judged with their cluster-mates (`two_pass_cluster`), each taking the choice."""
    pending = [group for group in groups if group.pending]
    for members in two_pass_cluster.clusters(pending).values():
        _gate_cluster(members, original, incumbent, rate)


def _gate_cluster(members, original, incumbent, rate):
    """One cluster's short groups judged together; each takes the shared choice (the incumbent without its render)."""
    spans = [cut_incumbent(incumbent.path, m, m.source.parent / "incumbent.wav", rate) for m in members]
    choice = two_pass_cluster.judge_cluster(members, spans, original, incumbent.path, rate)
    for member, span in zip(members, spans):
        apply_choice(member, choice, span, incumbent)
        member.pending = False


def _decide_and_gate(mode, group, source, folder, rate, tape):
    """`_decide`, then the incumbent gate when there is an incumbent; `tape` is `(tape_engine, incumbent)`."""
    tape_engine, incumbent = tape
    skip_own = incumbent is not None and not cfg.TWO_PASS_ENGINE_CANDIDATE
    if not _decide(mode, group, source, folder, rate, tape_engine, skip_own):
        return False
    if incumbent is not None:
        add_presets(group, source, folder, rate)
        two_pass_search.add_search(group, source, folder, rate, incumbent)
        two_pass_switch.add_switches(group, source, folder, rate, incumbent)
        two_pass_switch.add_regions(group, folder, rate, incumbent)
        group.source, group.pending = source, judged_with_cluster(group, rate)
        if not group.pending:
            gate(group, source, folder, incumbent, rate)
    return True


def judged_with_cluster(group, rate):
    """Whether the group waits for its cluster's gate: `two_pass_cluster_gate` or `two_pass_judge_own_span` on (the
    latter falls back to its cluster, then to padding) and its own time under the ear's window."""
    return (cfg.TWO_PASS_CLUSTER_GATE or cfg.TWO_PASS_JUDGE_OWN_SPAN) and two_pass_cluster.is_short(group, rate)


def _engine_available(engine):
    """Whether `engine` can run here: the neural denoiser for APL, the binary for cathar."""
    from . import auto_scanner

    if engine == CATHAR:
        return auto_scanner._cathar_available()
    return auto_scanner._neural_denoiser_available()


def _preset_stamp(name, preset, strategy):
    """The fingerprint of a preset's render inputs: its name, engine and overrides, the strategy and the configuration."""
    return fingerprint(name, preset, strategy, config_digest())


def preset_judged_seconds(group, rate):
    """The length of the group file, its padded pieces, in seconds at `rate`: what the preset length check counts.

    The per-group gate judges this padded file. The cluster gate (`two_pass_cluster_gate`) and the own-span judge
    (`two_pass_judge_own_span`) judge other spans and do not use this count yet.
    """
    return sum(hi - lo for lo, hi, _offset in group.pieces) / float(rate)


def _presets_wanted(group, rate):
    """Whether the group's presets can be rendered and judged: some enabled, an interpreter, a span the ear reads."""
    return bool(cfg.TWO_PASS_CANDIDATES) and children_judgeable(group, rate, ("Setting presets", "Presets"))


def children_judgeable(group, rate, labels):
    """Whether child renders of the group can run and be judged: an interpreter, a span the ear reads; `labels` name
    them in the two skip messages."""
    if getattr(sys, "frozen", False):
        log_msg(f"    [Two-pass] {labels[0]} need a Python interpreter; skipped in this build.")
        return False
    seconds = preset_judged_seconds(group, rate)
    if seconds < cfg.TWO_PASS_PRESET_MIN_S:
        log_msg(f"    [Two-pass] {labels[1]} skipped: the group's judged span ({seconds:.1f} s) is under {cfg.TWO_PASS_PRESET_MIN_S:g} s.")
        return False
    return True


@timed("group presets")
def add_presets(group, source, folder, rate):
    """Each enabled preset's render of the group, one child at a time, under the preset's name in `group.renders`.

    A preset whose engine cannot run here is skipped; one whose child fails is left out with a WARNING, so the gate
    chooses among what rendered. `two_pass_candidates: []` runs nothing, and neither does a group the ear cannot
    judge (`preset_judged_seconds` under `two_pass_preset_min_s`, the judge's 15 s window).
    """
    if not _presets_wanted(group, rate):
        return
    seen = _engine_render_keys(group, source)
    for name in cfg.TWO_PASS_CANDIDATES:
        preset = cfg.TWO_PASS_PRESETS[name]
        if not _engine_available(preset["engine"]):
            log_msg(f"    [Two-pass] Preset {name}: {preset['engine']} is not installed; skipped.")
            continue
        _preset_or_reuse(group, (source, folder), name, preset, seen)


def render_key(engine, overrides, strategy, source):
    """The full inputs of a render: the engine, the overlay applied to the complete resolved configuration (not
    `config_digest`, which leaves keys out), the strategy and the source's bytes. Equal keys render equal bytes."""
    from . import two_pass_presets as presets

    return fingerprint(engine, presets.overlay(cfg.CONFIG, overrides), _plain(strategy), file_sha256(source))


def _engine_render_keys(group, source):
    """`{render_key: name}` of the group's engine renders made with the configuration as it is (the incumbent span
    is not one: it is cut from another file)."""
    return {
        render_key(engine, {}, group.strategies[engine], source): engine
        for engine in (APL, CATHAR)
        if engine in group.renders and engine in group.strategies
    }


def _preset_or_reuse(group, where, name, preset, seen):
    """The preset's render, or the earlier render whose key it shares (the same inputs, so the same bytes);
    `where` is `(source, folder)`."""
    source, folder = where
    engine = preset["engine"]
    group.strategies[engine] = group.strategies.get(engine) or _scanned(group, source, engine)
    key = render_key(engine, preset["overrides"], group.strategies[engine], source)
    if key in seen:
        group.renders[name], group.strategies[name] = group.renders[seen[key]], group.strategies[engine]
        log_msg(f"    [Two-pass] Preset {name}: the same render inputs as {seen[key]}; its render is reused.")
        return
    render_preset(group, source, folder, name, preset)
    if name in group.renders:
        seen[key] = name


def render_preset(group, source, folder, name, preset):
    """One preset's render into `group.renders[name]`; any failure, preparation included, logs a WARNING and adds
    nothing."""
    from . import memory_guard

    try:
        group.renders[name] = _preset_render(group, source, folder, name, preset)
    except Exception as exc:
        memory_guard.reraise_unrecoverable(exc)
        log_msg(f"    [Two-pass] WARNING: preset {name} failed ({exc}); left out of the gate.", level="WARNING")
        return
    group.strategies[name] = group.strategies[preset["engine"]]


def _unfinished_cleared(preset_dir, read_result):
    """`preset_dir`, emptied unless its child recorded a finished render (`rendered.txt`).

    A child killed mid-render leaves half-written files, and every stage skips on an existing file name, so a resume
    would otherwise reuse them.
    """
    if preset_dir.exists() and read_result(preset_dir) is None:
        shutil.rmtree(preset_dir)
    return preset_dir


def _preset_render(group, source, folder, name, preset):
    """Scans (once per engine), prepares the preset's folder and renders it in a child; returns the restored WAV."""
    from . import two_pass_presets as presets

    engine = preset["engine"]
    strategy = group.strategies.get(engine) or _scanned(group, source, engine)
    group.strategies[engine] = strategy
    preset_dir = _unfinished_cleared(folder / f"preset_{name}", presets.read_result)
    preset_dir = fresh_dir(preset_dir, _preset_stamp(name, preset, _plain(strategy)))
    presets.seed_from(folder, preset_dir, engine)
    overlay = presets.write_overlay(preset_dir, cfg.CONFIG, preset["overrides"])
    return presets.run_child(source, preset_dir, engine, strategy, overlay, folder.parent / "stage_cache")


def _tape_engine(mode, original):
    """The single pass's engine: in auto the scanner's pick on the whole tape, else the mode."""
    return _tape_scan(mode, original)[0]


def _tape_scan(mode, original):
    """`(engine, strategy)` of the single pass: in auto the scanner's pick and the AUTO strategy the single pass runs it
    with (`processing._process_auto_mode`); in a fixed mode the mode and None (`render_incumbent` scans for it)."""
    if mode != AUTO:
        return mode, None
    strategy = _scan(original, AUTO)
    return strategy.get("mode"), strategy


@dataclass
class Incumbent:
    """The single pass's render of the whole tape and the strategy it ran with; for the switch and the region choice
    (`modules/two_pass_switch.py`) also its engine, the tape, its folder and pre-conditioned audio, the whole-tape
    alternates and the tape-context folders learned from it."""

    path: Path
    strategy: dict
    engine: str = None
    original: Path = None
    folder: Path = None
    reference: Path = None
    alternates: dict = field(default_factory=dict)
    contexts: dict = field(default_factory=dict)
    whole_verdict: object = None


@timed("incumbent render")
def render_incumbent(original, folder, engine, strategy=None, duration=None):
    """The single pass on the whole `original` with `engine`, through the same `render` path as the groups.

    In auto `strategy` is the AUTO scan's (`_tape_scan`), the one the single pass runs its engine with, so the incumbent
    is that pass exactly; without one the engine's own scan is taken, as a fixed mode's single pass does. `duration` is
    the single pass's `total_duration` (the video's, from `run`).
    """
    if strategy is None:
        strategy = _scan(original, engine)
    frames = sf.info(str(original)).frames
    fresh_dir(folder / INCUMBENT, fingerprint(engine, strategy, frames, duration, config_digest()))
    write_timeline(folder, folder / INCUMBENT, [(0, frames, 0)])
    path = render(original, folder / INCUMBENT, engine, strategy, duration)
    reference = PRECONDITIONED.get(str(Path(folder / INCUMBENT)))
    return Incumbent(path, strategy, engine, Path(original), folder / INCUMBENT, reference)


def cut_incumbent(incumbent_wav, group, path, rate_in):
    """The incumbent render cut at `group.pieces` (tape samples at `rate_in`) into `path`, in the group file's layout.

    Each piece starts at render sample `round(offset * rate_out / rate_in)` of the cut, the position `stitch` reads it
    from, so the span stitches exactly like a group render.
    """
    with sf.SoundFile(str(incumbent_wav)) as reader:
        rate_out, channels = reader.samplerate, reader.channels
        with sf.SoundFile(str(path), "w", rate_out, channels, "FLOAT") as writer:
            for lo, hi, offset in group.pieces:
                count = _render_pos(offset, hi - lo, rate_in, rate_out) - _render_pos(offset, 0, rate_in, rate_out)
                writer.write(_read_at(reader, _render_pos(0, lo, rate_in, rate_out), count))
    return path


def _read_at(reader, first, count):
    """`count` frames of `reader` from `first`, zero-padded before its start and past its end."""
    before = min(count, max(0, -first))
    reader.seek(max(0, min(first + before, reader.frames)))
    data = reader.read(count - before, dtype="float32", always_2d=True)
    return np.pad(data, ((before, count - before - len(data)), (0, 0)))


@timed("group incumbent gate")
def gate(group, source, folder, incumbent, rate):
    """The incumbent's span against the group's renders; the group keeps the span unless the ear prefers a render.

    A winning render is brought to the incumbent span's loud level, not its source's: a kept span is stitched as it is
    (gain 1), so matching the replaced ones to the single pass keeps the seams between kept and replaced groups level.
    """
    from .ear import judge

    span = cut_incumbent(incumbent.path, group, folder / "incumbent.wav", rate)
    judged_source, judged = judged_files(group, source, {INCUMBENT: span, **group.renders}, folder, rate)
    held = judge.judge(judged_source, judged[INCUMBENT])
    verdicts = {engine: judge.judge(judged_source, judged[engine]) for engine in group.renders}
    choice = two_pass_whole_gate.recheck(judge.prefer_over(held, verdicts), group, (held, verdicts), (span, incumbent), rate)
    texts = ", ".join(gate_text(engine, verdict, held, choice) for engine, verdict in verdicts.items())
    log_msg(f"    [Two-pass] Incumbent gate: {choice} ({verdict_text(INCUMBENT, held)}, {texts})")
    return apply_choice(group, choice, span, incumbent)


def judged_files(group, source, files, folder, rate):
    """`(source, {name: path})` the ear reads: trimmed to the group's own span with `two_pass_judge_own_span` (only
    a group of at least the ear's window reaches here then; a shorter one is judged with its cluster), else as given.
    Only the decision moves: the level gain and the stitch read the untrimmed files."""
    if not cfg.TWO_PASS_JUDGE_OWN_SPAN:
        return source, files
    return two_pass_cluster.own_files(group, source, files, folder / "own", rate)


def apply_choice(group, choice, span, incumbent):
    """The group takes `choice`, level-matched to its incumbent `span`; the incumbent when it has no such render."""
    if choice not in group.renders or choice == INCUMBENT:
        group.renders[INCUMBENT], group.strategies[INCUMBENT] = span, incumbent.strategy
        group.engine, group.gain = INCUMBENT, 1.0
        return INCUMBENT
    group.engine, group.gain = choice, level_gain(span, group.renders[choice])
    return choice


@timed("sync and mux")
def _mux(work_dir, original_wav, restored, sync_method, outputs):
    """Syncs `restored` to the tape and muxes it; `outputs` is `(video_path, final_output_video, video_dur)`."""
    from . import processing

    video_path, final_output_video, video_dur = outputs
    log_msg("  [Step 3/4] Smart Audio Sync (Two-pass)...")
    aligned = processing.stage_output(work_dir, "aligned", restored)
    processing._align_stems(original_wav, restored, aligned, sync_method=sync_method, length_preserving=True)
    processing._final_mux_single_audio_step(video_path, aligned, final_output_video, total_duration=video_dur)


@timed("stitch")
def _restored(groups, incumbent, original_wav, folder, rate):
    """The incumbent render when every group kept it, else the groups' winners stitched."""
    if all(group.engine == INCUMBENT for group in groups):
        log_msg("  [Two-pass] Every group keeps the single pass: muxing the incumbent render.")
        return incumbent.path
    total = sf.info(str(original_wav)).frames
    blended = two_pass_switch.restore_blended(groups, incumbent, folder, rate, total)
    if blended is not None:
        return blended
    return stitch(groups, rate, total, folder / "stitched.wav", two_pass_switch.pad_samples(rate))


@timed_run
def run(mode, work_dir, original_wav, video_path, final_output_video, video_dur):
    """Pass 1 and pass 2 for one tape; False when the tape is one scene (or no engine applies) and the single pass runs.

    The preconditions are checked before the whole-tape incumbent is rendered, so a tape two-pass cannot take costs no
    render; should the groups still fail after it, the incumbent (the single pass itself) is muxed. With
    `two_pass_wow_correct` every later step (the scans, the renders, the sync reference) reads the scenes' wow-corrected
    source (`wow_correct.apply`), which keeps each scene's length; off, it reads `original_wav` itself.
    """
    _SCAN_MEMO.clear()
    segmentation = _segmentation(original_wav, work_dir)
    if len(segmentation.scenes) < 2:
        log_msg("  [Two-pass] Pass 1: one scene: the single pass runs unchanged.")
        return False
    log_msg(f"  [Two-pass] Pass 1: {len(segmentation.scenes)} scenes, {len(segmentation.events)} short events.")
    _log_scenes(segmentation, segmentation.rate)
    original_wav = wow_correct.apply(original_wav, work_dir, segmentation)
    tape_engine, tape_strategy = _tape_scan(mode, original_wav)
    if not _applies(mode, tape_engine):
        return False
    folder = Path(work_dir) / "two_pass"
    incumbent = render_incumbent(original_wav, folder, tape_engine, tape_strategy, video_dur)
    incumbent.alternates = two_pass_switch.render_alternates(original_wav, folder, incumbent, video_dur)
    restored, sync_method = _pass_two(mode, segmentation, original_wav, folder, (tape_engine, incumbent))
    _mux(work_dir, original_wav, restored, sync_method, (video_path, final_output_video, video_dur))
    return True


def _applies(mode, tape_engine):
    """Whether pass 2 can render groups: an engine of two-pass, and in auto the per-scene switch on."""
    return tape_engine in (APL, CATHAR) and (mode != AUTO or cfg.TWO_PASS_ENGINE_PER_SCENE)


def _pass_two(mode, segmentation, original_wav, folder, tape):
    """`(restored, sync_method)`: the groups gated against the incumbent, or the incumbent when they cannot render."""
    tape_engine, incumbent = tape
    groups = group_scenes(segmentation.scenes)
    rate = segmentation.rate
    if not _render_groups(mode, groups, original_wav, folder, rate, segmentation.events, tape_engine, incumbent):
        log_msg("  [Two-pass] No engine for a group: muxing the incumbent render (the single pass).")
        return incumbent.path, incumbent.strategy.get("sync_method")
    (folder / "groups.json").write_text(json.dumps([{"key": list(g.key), "engine": g.engine} for g in groups]), encoding="utf-8")
    return _restored(groups, incumbent, original_wav, folder, rate), _sync_method(groups)
