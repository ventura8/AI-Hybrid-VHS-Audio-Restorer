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
one scene is one region, its whole single pass the incumbent (`two_pass_one_scene_regions`, on;
`modules/two_pass_region.py`). With that key off it returns False here and runs the single pass
unchanged, byte for byte; with `two_pass_control_curves` or `two_pass_tracked_print` on it first
writes the whole-tape timeline into the work folder, so the single pass's stages follow pass 1's
rows (a zero table still keeps the bytes).

The single pass is the incumbent (2026-12-01: the ear read v1.5.0's two-pass worse than it on
three Gold tapes, HT08's pause hiss tail +3.9 dB, HT17's pump +13.3, HT10's hiss under
the programme +0.8). It is rendered once on the whole tape, cut at each group's pieces, and a
group keeps that span unless a render of its own passes the incumbent gate's applicable bound
rule, moves no reading of `judge.MOVE_GUARDS` past its `max_move` against it, and wins outside
the ties (`judge.prefer_over`). When every group keeps it, the incumbent render is muxed as it
is. In auto the incumbent runs the engine with the whole tape's AUTO strategy, as
`processing._process_auto_mode` does. APL's music stem path (`apl_music_stem_path`, off by
default) is not used inside two-pass: `render` runs the mode's `restore_step`.

`two_pass_model_switch` (off) and `two_pass_region_select` (on) add candidates to the same gate and join a kept one
through the gain-domain blend (`modules/two_pass_switch.py`, `modules/region_blend.py`).
"""

import copy
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import soundfile as sf

from . import (
    analysis_timeline,
    config,
    mains_vote,
    planned_hiss,
    two_pass_cathar_auto,
    two_pass_cluster,
    two_pass_concurrency,
    two_pass_disk,
    two_pass_fallback,
    two_pass_outcome,
    two_pass_parallel,
    two_pass_region,
    two_pass_reuse,
    two_pass_search,
    two_pass_sha,
    two_pass_stage_share,
    two_pass_switch,
    two_pass_whole_gate,
    verified_repair,
    vhs_analysis,
    vhs_segments,
    wow_correct,
)
from .clip_native import tape as clip_tape
from .gate_text import pick_replay_text, verdict_text
from .log_context import log_prefix

# The stitch, the presets and the incumbent gate live in their own modules (`two_pass_stitch`, `two_pass_group_presets`,
# `two_pass_incumbent`); every name stays importable from here, and the names they call back through this module
# (`render`, `_scan`, `_scanned`, `level_gain`, `render_key`, `_engine_available`, `_blend`, `BLOCK`) are looked up here.
from .two_pass_group_presets import (
    _engine_available,
    _engine_render_keys,
    _preset_or_reuse,
    _preset_render,
    _preset_stamp,
    _presets_wanted,
    _unfinished_cleared,
    add_presets,
    children_judgeable,
    configured_model_stamps,
    preset_judged_seconds,
    render_key,
    render_preset,
)
from .two_pass_incumbent import (
    INCUMBENT,
    Incumbent,
    _gate_cluster,
    _gate_short,
    apply_choice,
    gate,
    judged_files,
    render_incumbent,
)
from .two_pass_maps import (
    set_group_maps,
    stamp_maps,
    timeline_enabled,
    warped_events,
    with_incumbent_maps,
    with_maps,
    write_defect_map,
    write_single_pass_timeline,
    write_timeline,
)
from .two_pass_sha import file_sha256
from .two_pass_stamps import _plain, config_digest, fingerprint, fresh_dir
from .two_pass_stitch import (
    BLOCK,
    LEVEL_FRAME,
    LOUD_PERCENTILE,
    MAX_GAIN_DB,
    SILENT_DB,
    Plan,
    _as_channels,
    _blend,
    _copy,
    _fade,
    _fit,
    _half_fade,
    _margin_periods,
    _ordered_scenes,
    _owners,
    _piece_of,
    _read_at,
    _read_span,
    _render_channels,
    _render_pos,
    _render_rate,
    _resampled_read,
    _scaled,
    _span,
    _write_scene,
    adaptive_fade,
    correlation,
    cut_incumbent,
    level_gain,
    loud_level_db,
    stitch,
    write_group_source,
)

# Each `@timed` step logs its elapsed time and `@timed_run` logs the run's totals per step (`two_pass_timing`):
# logging only, no audio or verdict reads them. `run` also starts and ends with the ear's memos cleared (`judge_memo`).
from .two_pass_timing import timed, timed_run
from .utils import log_msg, submit_in_context

# Kept as the module's long-standing public test and integration alias.
cfg = config

# The re-exported names (the module's own stay importable as before).
__all__ = [
    "_plain",
    "sys",
    "BLOCK",
    "INCUMBENT",
    "Incumbent",
    "LEVEL_FRAME",
    "LOUD_PERCENTILE",
    "MAX_GAIN_DB",
    "Plan",
    "SILENT_DB",
    "_as_channels",
    "_blend",
    "_copy",
    "_engine_available",
    "_engine_render_keys",
    "_fade",
    "_fit",
    "_gate_cluster",
    "_gate_short",
    "_half_fade",
    "_margin_periods",
    "_ordered_scenes",
    "_owners",
    "_piece_of",
    "_preset_or_reuse",
    "_preset_render",
    "_preset_stamp",
    "_presets_wanted",
    "_read_at",
    "_read_span",
    "_render_channels",
    "_render_pos",
    "_render_rate",
    "_resampled_read",
    "_scaled",
    "_span",
    "_unfinished_cleared",
    "_write_scene",
    "adaptive_fade",
    "add_presets",
    "apply_choice",
    "children_judgeable",
    "correlation",
    "cut_incumbent",
    "file_sha256",
    "gate",
    "judged_files",
    "level_gain",
    "loud_level_db",
    "preset_judged_seconds",
    "render_incumbent",
    "render_key",
    "render_preset",
    "stitch",
    "write_group_source",
]

APL, CATHAR, AUTO = "auto_pure_linear", "cathar", "auto"
MODES = (AUTO, APL, CATHAR)
# The pre-conditioned audio each render folder's chain ran on (the whole tape's, for the switch's tape prints).
PRECONDITIONED = {}
_PRECONDITIONED_LOCK = threading.Lock()
_SCAN_LOCK = threading.Lock()
_SCAN_LOCKS = {}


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
    defect_map: dict | None = None
    cathar_repair_map: dict | None = None
    notch_span_map: dict | None = None
    gate_defect_map: dict | None = None
    source: Path | None = None
    pending: bool = False
    failed: bool = False
    number: int = 0
    blended: set[str] = field(default_factory=set)

    def seconds(self, rate):
        """The group's scene time (padding excluded)."""
        return sum(scene.stop - scene.start for scene in self.scenes) / float(rate)


def wanted(mode):
    """Whether the two-pass flow applies to `mode`."""
    return config.TWO_PASS_ENABLE and mode in MODES


@two_pass_outcome.counts_regions
def group_scenes(scenes):
    """Groups of scenes sharing a noise cluster, a route and a damage profile, in order of first appearance."""
    groups = {}
    for scene in scenes:
        key = (scene.cluster, scene.route, bool(scene.damage.get("crackle")), bool(scene.damage.get("clipped")))
        groups.setdefault(key, Group(key, [])).scenes.append(scene)
    return list(groups.values())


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
    return with_maps(group, strategy)


def _scan_lock(key):
    """The lock of one scan key, so two engines may scan together."""
    with _SCAN_LOCK:
        return _SCAN_LOCKS.setdefault(key, threading.Lock())


def _memo_scan(source, engine):
    """`_scan(source, engine)`, once per (content, engine) in this run; a deep copy, so a caller's edits stay its own."""
    if not Path(source).is_file():
        return _scan(source, engine)
    key = (file_sha256(source), engine, *mains_vote.family_stamp())
    with _scan_lock(key):
        if key not in _SCAN_MEMO:
            _SCAN_MEMO[key] = _shared_scan(source, engine)
        return copy.deepcopy(_SCAN_MEMO[key])


def _shared_scan(source, engine):
    """`_scan`, reused from the job cache when the same file and engine were scanned already."""
    if not two_pass_stage_share.active():
        return _scan(source, engine)
    share_key = two_pass_stage_share.key_of(file_sha256(source), engine, config_digest(), *mains_vote.family_stamp())
    return two_pass_stage_share.through_scan(share_key, lambda: _scan(source, engine))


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
    engine_dir = Path(folder) / engine
    strategy = two_pass_cathar_auto.for_render(engine, strategy)
    wanted = two_pass_reuse.digest(folder, engine, strategy)
    with analysis_timeline.render_timeline(folder, timeline_enabled()):
        return two_pass_reuse.guarded(
            engine_dir, wanted, lambda: _chain(processing, (source, folder, engine_dir), engine, strategy, duration)
        )


def _chain(processing, where, engine, strategy, duration):
    """The engine's pre-conditioning and restore step in `engine_dir`; `where` is `(source, folder, engine_dir)`."""
    source, folder, engine_dir = where
    clean, strategy = processing._resolve_preconditioned_audio(engine_dir, source, duration, engine, strategy)
    with _PRECONDITIONED_LOCK:
        PRECONDITIONED[str(Path(folder))] = clean
    clean, strategy = verified_repair.after_precondition(clean, strategy, folder)
    step, dir_name = _mode(engine).restore_step(strategy)
    out_dir = engine_dir / dir_name
    out_dir.mkdir(exist_ok=True)
    produced = step(clean, out_dir, total_duration=duration)
    return Path(verified_repair.after_engine(produced, strategy, folder, clean if engine == CATHAR else None, clean))


def rule_engine(mode, group, tape_engine):
    """The engine the rules give `group`: the mode's own, or in auto the whole tape's (the single pass's pick).

    The scanner's engine rule was set on whole files: on a group's own audio it sent speech to cathar (HT10's 329 s
    of interview, 2026-12-01), where the ear read more hiss in the pauses. A group leaves the tape's engine only when
    the ear prefers the other one outside the ties (`two_pass_engine_ear_pick`).
    """
    if mode != AUTO:
        return mode
    if not config.TWO_PASS_ENGINE_PER_SCENE:
        return None
    return _auto_engine(group, tape_engine)


def _auto_engine(group, tape_engine):
    """In auto, cathar on a damaged group when the rule asks for it, else the tape's engine when it is one of two-pass."""
    damaged = group.key[2] or group.key[3]
    if config.TWO_PASS_RULE_DAMAGE_CATHAR and damaged:
        return CATHAR
    return tape_engine if tape_engine in (APL, CATHAR) else None


def _ear_pick(group, source, folder, default):
    """Both engines on the group; the ear keeps one (`judge.prefer`)."""
    from .ear import judge

    for engine in (APL, CATHAR):
        if engine not in group.renders:
            strategy = group.strategies.get(engine) or _scanned(group, source, engine)
            group.strategies[engine] = strategy
            group.renders[engine] = render(source, folder, engine, strategy)
    verdicts = two_pass_parallel.judge_named(source, group.renders, [APL, CATHAR])
    choice = judge.prefer(verdicts, default, config.EAR_JUDGE_PREFER_MUSIC)
    _warn_unread(verdicts, default)
    entries = ", ".join(verdict_text(e, v) for e, v in verdicts.items())
    log_msg(f"    [Two-pass] Ear pick: {choice} (rule {default}; {entries})" + pick_replay_text(verdicts, judge.RANKING))
    return choice


def _warn_unread(verdicts, default):
    """A WARNING when the ear read no render, so a pick that did nothing is not silent."""
    if all(verdict.distance is None for verdict in verdicts.values()):
        log_msg(f"    [Two-pass] WARNING: the ear read neither render; keeping the rule's {default}.", level="WARNING")


def engine_candidate_on():
    """Whether a group also renders the tape's own engine: `two_pass_engine_candidate`, never with region selection,
    whose whole-tape versions replace every group render (a copied old configuration may still set the key)."""
    return config.TWO_PASS_ENGINE_CANDIDATE and not config.TWO_PASS_REGION_SELECT


def _log_ignored_keys():
    """One line naming the group-render keys that are on but do nothing under region selection."""
    keys = {"two_pass_engine_candidate": config.TWO_PASS_ENGINE_CANDIDATE, "two_pass_engine_ear_pick": config.TWO_PASS_ENGINE_EAR_PICK}
    ignored = [key for key, on in keys.items() if on]
    if config.TWO_PASS_REGION_SELECT and ignored:
        log_msg(f"  [Two-pass] No effect with two_pass_region_select on: {', '.join(ignored)} (whole-tape versions stand in for both).")


def whole_tape_stands(engine, tape_engine):
    """Whether a whole-tape render stands for the group's own one: the incumbent when the group keeps the tape's engine,
    and `two_pass_region_select`'s candidates for every engine, so that no group is then rendered as a bare section."""
    return engine == tape_engine or config.TWO_PASS_REGION_SELECT


@timed("group engine renders")
def _decide(mode, group, source, folder, rate, tape_engine=None, skip_own=False):
    """Sets the group's engine, renders it with the group's own scan, and matches its level to the group's source.

    With `skip_own` (an incumbent and `engine_candidate_on` false) a group a whole-tape render stands for
    (`whole_tape_stands`) is not rendered with its engine: that whole-tape
    span stands for the render, and the gate weighs it against the other engine
    (rendered where the ear pick asks for it) and the presets. `group.engine` then names the tape's engine with no
    render until the gate sets the choice.
    """
    engine = rule_engine(mode, group, tape_engine)
    if engine is None:
        return False
    group.strategies[engine] = group.strategies.get(engine) or _scanned(group, source, engine)
    if skip_own and whole_tape_stands(engine, tape_engine):
        _render_other(mode, group, (source, folder, rate), engine)
        group.engine = tape_engine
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


def _wants_ear_pick(mode, group, rate):
    """True when auto lets the ear choose the engine of a group this long; never with region selection, which judges
    whole-tape versions instead of group renders."""
    if config.TWO_PASS_REGION_SELECT:
        return False
    return mode == AUTO and config.TWO_PASS_ENGINE_EAR_PICK and group.seconds(rate) >= config.TWO_PASS_EAR_PICK_MIN_S


def _sync_method(groups):
    methods = {group.strategies.get(group.engine, {}).get("sync_method") for group in groups}
    return "dtw" if "dtw" in methods else next(iter(methods - {None}), None)


@timed("pass 1")
def _segmentation(original, work_dir):
    analysis = vhs_analysis.analyse(original, work_dir, config.TWO_PASS_HOP_MS / 1000.0)
    searcher = (config.TWO_PASS_SEGMENTER, config.TWO_PASS_BOCPD_LAMBDA)
    segmentation = vhs_segments.segment(analysis, vhs_segments.MIN_SCENE_S, config.TWO_PASS_EVENT_MAX_S, searcher)
    (Path(work_dir) / "vhs_segments.json").write_text(segmentation.to_json(), encoding="utf-8")
    write_defect_map(original, work_dir, analysis)
    return segmentation


def _group_stamp(group, pad, tape, events):
    """The fingerprint of a group's render inputs: its scenes, the padding, its key, `tape`, the events it repairs and
    the configuration; an APL group also its models' weights (`configured_model_stamps`)."""
    bounds = [(scene.start, scene.stop) for scene in group.scenes]
    repaired = list(events) if config.TWO_PASS_REPAIR_EVENTS else []
    return fingerprint(
        bounds,
        pad,
        list(group.key),
        list(tape),
        repaired,
        config_digest(),
        *mains_vote.family_stamp(),
        *stamp_maps(group),
        *configured_model_stamps(group.engine),
    )


def _strategy_of(incumbent):
    """The incumbent's strategy (None without one)."""
    return incumbent.strategy if incumbent else None


def _render_groups(mode, groups, original, folder, rate, events=(), tape_engine=None, incumbent=None, sources=None):
    pad = two_pass_switch.pad_samples(rate)
    if tape_engine is None:
        tape_engine = _tape_engine(mode, original)
    events = warped_events(events, folder, rate)
    where = (original, folder, rate, pad, (mode, tape_engine, _strategy_of(incumbent)), events)
    if sources is not None:
        return _render_held(mode, groups, where, (sources, tape_engine, incumbent))
    active = two_pass_concurrency.active_worker()
    if active is not None:
        return _render_on(active, mode, groups, where, (tape_engine, incumbent), original, rate)
    with two_pass_concurrency.worker() as worker:
        return _render_on(worker, mode, groups, where, (tape_engine, incumbent), original, rate)


def _render_on(worker, mode, groups, where, tape, original, rate):
    """Queues cathar when a worker is present, decides every group, then the cluster gates."""
    tape_engine, incumbent = tape
    queued = _queue_cathar(worker, mode, groups, where, incumbent)
    if not _decide_all(mode, groups, where, (queued, tape_engine, incumbent)):
        two_pass_concurrency.abort_active()
        return False
    return _gates_done(groups, original, incumbent, rate)


def _render_held(mode, groups, where, tape):
    """Decides groups whose sources and cathar renders were started beside the incumbent."""
    sources, tape_engine, incumbent = tape
    worker = two_pass_concurrency.active_worker()
    if worker is not None:
        _queue_prepared(worker, mode, groups, sources, where[2], (tape_engine, incumbent), None)
    if not _decide_all(mode, groups, where, (sources, tape_engine, incumbent)):
        two_pass_concurrency.abort_active()
        return False
    return _gates_done(groups, where[0], incumbent, where[2])


def _decide_all(mode, groups, where, tape):
    """Every group decided (renders and candidates); gates run after, in group order when parallel.

    Stops on the first failed group so the worker can abort without deciding the rest.
    """
    for index, group in enumerate(groups):
        if not _decide_group(mode, index, group, where, tape):
            return False
    if two_pass_parallel.enabled():
        _gate_ready(groups, where[2], tape[2])
    return True


def _gate_ready(groups, rate, incumbent):
    """The incumbent gate of every group that is not waiting for its cluster."""
    if incumbent is None:
        return
    jobs = [_gate_job(group, rate, incumbent) for group in groups if not group.pending]
    _run_group_gates(jobs)
    two_pass_fallback.keep_failed(groups, incumbent, rate)


def _run_group_gates(jobs):
    """The group gates, serial when the whole-file check is on."""
    if config.TWO_PASS_GATE_WHOLE_FILE_CHECK or config.TWO_PASS_GATE_WHOLE_FILE_CUMULATIVE:
        for group, thunk in jobs:
            two_pass_fallback.held_gate(group, thunk)
        return
    two_pass_parallel.judge_groups(jobs)


def _gate_job(group, rate, incumbent):
    """`(group, thunk)` of one group's incumbent gate."""
    folder = Path(group.source).parent
    return group, lambda g=group, f=folder: gate(g, g.source, f, incumbent, rate)


def _gates_done(groups, original, incumbent, rate):
    """Cluster gates and the group log; True."""
    two_pass_fallback.held_clusters(groups, lambda: _gate_short(groups, original, incumbent, rate))
    two_pass_fallback.keep_failed(groups, incumbent, rate)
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
    set_group_maps(folder, original, group, (rate, pad))
    group_dir = fresh_dir(folder / f"group_{index:02d}", _group_stamp(group, pad, tape, events))
    group.number = index + 1
    source = write_group_source(original, group, group_dir, pad)
    write_timeline(folder, group_dir, group.pieces)
    if config.TWO_PASS_REPAIR_EVENTS:
        group.events = group_events(events, group, rate)
    return source


def _queue_cathar(worker, mode, groups, where, incumbent):
    """With a worker, every group prepared and each cathar render the serial flow asks for queued on it, in group
    order (`modules/two_pass_concurrency.py`); returns the sources (None without a worker)."""
    if worker is None:
        return None
    sources = [_prepare_group(index, group, where) for index, group in enumerate(groups)]
    longest = _longest_seconds(sources)
    for index, (group, source) in enumerate(zip(groups, sources)):
        if _wants_cathar(mode, group, where[2], (where[4][1], incumbent)):
            _queue_group_cathar(worker, (index, mode, longest), group, source)
    return sources


def _longest_seconds(sources):
    """The longest group file's length in seconds (the APL render the concurrent cathar render may meet)."""
    return max([sf.info(str(source)).duration for source in sources] or [0.0])


def _wants_cathar(mode, group, rate, tape):
    """Whether `_decide` renders cathar for `group`; `tape` is `(tape_engine, incumbent)`."""
    tape_engine, incumbent = tape
    engine = rule_engine(mode, group, tape_engine)
    skip_case = incumbent is not None and not engine_candidate_on() and whole_tape_stands(engine, tape_engine)
    return two_pass_concurrency.wants_cathar(engine, skip_case, _wants_ear_pick(mode, group, rate), CATHAR)


def _queue_group_cathar(worker, place, group, source):
    """The group's cathar scan (kept for `_decide`) and its render queued on `worker`, started only while the RAM a
    concurrent render needs (`batch_jobs.concurrent_render_ram_gb`, the group file's length) is free; `place` is
    `(index, mode, longest)`. A render whose peak and the APL chain's on the `longest` group do not fit the machine
    together (`two_pass_concurrency.runs_beside`) is not queued: the serial flow renders it after the APL render."""
    from . import batch_jobs

    index, mode, longest = place
    seconds = sf.info(str(source)).duration
    folder = source.parent
    key = two_pass_concurrency.render_key(folder, CATHAR)
    if worker.queued(key):
        return
    if not two_pass_concurrency.runs_beside(seconds, longest):
        log_msg(f"    [Two-pass] Group {index + 1}: cathar and APL do not fit in RAM together; cathar renders after APL.")
        return
    strategy = group.strategies.get(CATHAR) or _scanned(group, source, CATHAR)
    group.strategies[CATHAR] = strategy
    label = two_pass_concurrency.group_label(index, CATHAR)
    need = batch_jobs.concurrent_render_ram_gb(mode, seconds)
    worker.submit(key, label, lambda: _render_now(source, folder, CATHAR, strategy), need)


def _log_groups(groups, rate):
    for index, group in enumerate(groups):
        log_msg(f"    [Two-pass] Group {index + 1} ({len(group.scenes)} scene(s), {group.seconds(rate):.0f} s): {group.engine}")


def _decide_and_gate(mode, group, source, folder, rate, tape):
    """`_decide`, then the incumbent gate when there is an incumbent; `tape` is `(tape_engine, incumbent)`."""
    tape_engine, incumbent = tape
    skip_own = incumbent is not None and not engine_candidate_on()
    if not _decide(mode, group, source, folder, rate, tape_engine, skip_own):
        return False
    if incumbent is not None:
        add_presets(group, source, folder, rate)
        two_pass_search.add_search(group, source, folder, rate, incumbent)
        two_pass_switch.add_switches(group, source, folder, rate, incumbent)
        two_pass_switch.add_regions(group, folder, rate, incumbent)
        group.source, group.pending = source, judged_with_cluster(group, rate)
        _gate_now(group, source, folder, incumbent, rate)
    return True


def _gate_now(group, source, folder, incumbent, rate):
    """The serial incumbent gate, skipped when the group waits for its cluster or the parallel path gates later."""
    if not group.pending and not two_pass_parallel.enabled():
        two_pass_fallback.held_gate(group, lambda: gate(group, source, folder, incumbent, rate))
        two_pass_fallback.keep_failed([group], incumbent, rate)


def judged_with_cluster(group, rate):
    """Whether the group waits for its cluster's gate: `two_pass_cluster_gate` or `two_pass_judge_own_span` on (the
    latter falls back to its cluster, then to padding) and its own time under the ear's window."""
    return (config.TWO_PASS_CLUSTER_GATE or config.TWO_PASS_JUDGE_OWN_SPAN) and two_pass_cluster.is_short(group, rate)


def _tape_engine(mode, original):
    """The single pass's engine: in auto the scanner's pick on the whole tape, else the mode."""
    return _tape_scan(mode, original)[0]


def _tape_scan(mode, original):
    """`(engine, strategy)` of the single pass: in auto the scanner's pick and the AUTO strategy the single pass runs it
    with (`processing._process_auto_mode`); in a fixed mode the mode and None (`render_incumbent` scans for it)."""
    if mode != AUTO:
        return mode, None
    strategy = _memo_scan(original, AUTO)
    return strategy.get("mode"), strategy


@timed("sync and mux")
def _mux(work_dir, original_wav, restored, sync_method, outputs):
    """Syncs `restored` to the tape and muxes it; `outputs` is `(video_path, final_output_video, video_dur)`."""
    from . import processing

    video_path, final_output_video, video_dur = outputs
    log_msg("  [Step 3/4] Smart Audio Sync (Two-pass)...")
    aligned = processing.stage_output(work_dir, "aligned", restored)
    processing._align_stems(original_wav, restored, aligned, sync_method=sync_method, length_preserving=True)
    processing._final_mux_single_audio_step(video_path, aligned, final_output_video, total_duration=video_dur)


@two_pass_outcome.records_choices
@timed("stitch")
def _restored(groups, incumbent, original_wav, folder, rate):
    """The incumbent render when every group kept it, else the groups' winners stitched."""
    if all(group.engine == INCUMBENT for group in groups):
        log_msg("  [Two-pass] Every group keeps the single pass: muxing the incumbent render.")
        return incumbent.path
    checked = two_pass_whole_gate.checked_blend(groups, incumbent)
    if checked is not None:
        log_msg("  [Two-pass] The blend the whole-tape check passed ships as it is.")
        return checked
    total = sf.info(str(original_wav)).frames
    blended = two_pass_switch.restore_blended(groups, incumbent, folder, rate, total)
    if blended is not None:
        return blended
    return stitch(groups, rate, total, folder / "stitched.wav", two_pass_switch.pad_samples(rate))


@two_pass_outcome.reports
@timed_run
def run(mode, work_dir, original_wav, video_path, final_output_video, video_dur):
    """Pass 1 and pass 2 for one tape; False when the single pass is to run: no engine applies, or the tape is one scene
    and is not taken as one region (`two_pass_region.one_scene_is_region`, `two_pass_one_scene_regions`).

    The preconditions are checked before the whole-tape incumbent is rendered, so a tape two-pass cannot take costs no
    render; should the groups still fail after it, the incumbent (the single pass itself) is muxed. With
    `two_pass_wow_correct` every later step (the scans, the renders, the sync reference) reads the scenes'
    wow-corrected source (`wow_correct.corrected_or_none`), which keeps each scene's length, or the source itself when
    no scene was corrected; off, it reads `original_wav` itself. A one-scene tape that is no region is, with the wow key
    on, the single pass on its wow-corrected source (`_one_scene_wow`); off, it returns False before anything is read
    or written, so its output keeps its bytes.
    """
    _SCAN_MEMO.clear()
    two_pass_sha.clear()
    _SCAN_LOCKS.clear()
    from . import separator_cache

    caches = (two_pass_stage_share.job(work_dir), separator_cache.hold_job())
    with two_pass_cathar_auto.running(mode), clip_tape(original_wav), caches[0], caches[1]:
        segmentation = _segmentation(original_wav, work_dir)
        outputs = (video_path, final_output_video, video_dur)
        if len(segmentation.scenes) >= 2 or two_pass_region.one_scene_is_region(segmentation):
            return _run_regions(mode, work_dir, original_wav, segmentation, outputs)
        log_msg("  [Two-pass] Pass 1: one scene: the single pass runs on the whole tape.")
        return one_scene(mode, work_dir, original_wav, segmentation, outputs)


def _run_regions(mode, work_dir, source_wav, segmentation, outputs):
    """Pass 2 over the scene groups, or over a one-scene tape as one group; False when no engine of two-pass applies (a
    one-scene tape then takes `one_scene`, as with its key off)."""
    two_pass_region.log_plan(segmentation)
    original_wav = wow_correct.corrected_or_none(source_wav, work_dir, segmentation) or source_wav
    tape_engine, tape_strategy = _tape_scan(mode, original_wav)
    if not _applies(mode, tape_engine):
        wow_correct.discard(original_wav, source_wav)
        two_pass_region.log_single_pass(segmentation)
        return len(segmentation.scenes) == 1 and one_scene(mode, work_dir, source_wav, segmentation, outputs)
    _log_ignored_keys()
    two_pass_region.log_left_out()
    folder = Path(work_dir) / "two_pass"
    two_pass_disk.warn_if_short(original_wav, folder)
    with planned_hiss.on_scenes(segmentation):
        restored, sync_method = _tape_and_groups(mode, original_wav, folder, segmentation, (tape_engine, tape_strategy, outputs[2]))
    _mux(work_dir, original_wav, restored, sync_method, outputs)
    return True


def _tape_and_groups(mode, original_wav, folder, segmentation, tape):
    """The incumbent (and region alternates), then pass 2; group cathar may start beside the incumbent."""
    tape_engine, tape_strategy, video_dur = tape
    if not two_pass_parallel.enabled():
        return _serial_tape(mode, original_wav, folder, segmentation, tape)
    with two_pass_concurrency.worker() as worker, ThreadPoolExecutor(max_workers=1, thread_name_prefix="two-pass-early") as pool:
        args = (worker, mode, segmentation, original_wav, folder, tape)
        pending = None if mains_vote.filters.SCANNER_MAINS_VOTE == "family" else submit_in_context(pool, _early_groups, *args)
        try:
            incumbent = two_pass_parallel.tape_renders(original_wav, folder, tape_engine, tape_strategy, video_dur)
        except BaseException as exc:
            two_pass_parallel.join_failed_tape((pool, pending), exc)
            raise
        with mains_vote.tape_family(original_wav):
            future = pending or submit_in_context(pool, _early_groups, *args)
            return _prepared_pass(future, mode, segmentation, original_wav, folder, (tape_engine, incumbent))


def _serial_tape(mode, original_wav, folder, segmentation, tape):
    """The serial schedule: incumbent and alternates, then the groups."""
    tape_engine, tape_strategy, video_dur = tape
    incumbent = two_pass_parallel.tape_renders(original_wav, folder, tape_engine, tape_strategy, video_dur)
    with mains_vote.tape_family(original_wav):
        return _pass_two(mode, segmentation, original_wav, folder, (tape_engine, incumbent))


def _prepared_pass(future, mode, segmentation, original, folder, tape):
    """Keep the completed single pass if group preparation failed recoverably."""
    try:
        early = future.result()
    except Exception as exc:
        return two_pass_fallback.whole_tape("group preparation", exc, tape[1], folder)
    return _pass_two(mode, segmentation, original, folder, tape, early)


def _early_groups(worker, mode, segmentation, original, folder, tape):
    """Prepared groups and queued cathar renders beside the coming incumbent, or None."""
    tape_engine, tape_strategy, duration = tape
    groups = group_scenes(segmentation.scenes)
    strategy = _mapped_tape_strategy(folder, original, tape_engine, tape_strategy)
    where = _group_where(mode, original, folder, segmentation, (tape_engine, strategy))
    sources = [_prepare_group(index, group, where) for index, group in enumerate(groups)]
    _scan_prepared(mode, groups, sources, tape_engine, where[2])
    if worker is not None and not two_pass_switch.region_select_on() and _early_fits(original, duration):
        _queue_prepared(worker, mode, groups, sources, where[2], (tape_engine, True), duration)
    return {"groups": groups, "sources": sources}


def _scan_prepared(mode, groups, sources, tape_engine, rate):
    """Each group's rule-engine scan, and the ear pick's pair, beside the incumbent."""
    for group, source in zip(groups, sources):
        _scan_group(mode, group, source, tape_engine, rate)


def _scan_group(mode, group, source, tape_engine, rate):
    """The scans `_decide` will ask for, stored on `group`."""
    engine = rule_engine(mode, group, tape_engine)
    if engine is None:
        return
    group.strategies[engine] = group.strategies.get(engine) or _scanned(group, source, engine)
    _scan_ear_pick(mode, group, source, rate)


def _scan_ear_pick(mode, group, source, rate):
    """Both engines' scans when the ear pick will render them."""
    if not _wants_ear_pick(mode, group, rate):
        return
    for engine in (APL, CATHAR):
        group.strategies[engine] = group.strategies.get(engine) or _scanned(group, source, engine)


def _mapped_tape_strategy(folder, original, engine, strategy):
    """The incumbent strategy after tape maps, without rendering."""
    scanned = _memo_scan(original, engine) if strategy is None else strategy
    mapped = two_pass_cathar_auto.for_render(engine, scanned)
    return with_incumbent_maps(folder, original, mapped)


def _early_fits(original, duration):
    """Whether a group cathar render may start beside the whole-tape incumbent."""
    from . import batch_jobs

    seconds = float(duration or sf.info(str(original)).duration)
    need = two_pass_concurrency.cathar_render_need_gb(seconds, batch_jobs.total_ram_gb())
    return two_pass_concurrency.runs_beside(seconds, seconds) and two_pass_concurrency.ram_fits(need)


def _group_where(mode, original, folder, segmentation, tape):
    """`where` of `_prepare_group`: `(original, folder, rate, pad, tape, events)`."""
    rate = segmentation.rate
    events = warped_events(segmentation.events, folder, rate)
    return (original, folder, rate, two_pass_switch.pad_samples(rate), (mode, tape[0], tape[1]), events)


def _queue_prepared(worker, mode, groups, sources, rate, tape, duration):
    """Queues each cathar group render the serial flow will ask for, beside the incumbent."""
    longest = max(float(duration or 0.0), _longest_seconds(sources))
    for index, (group, source) in enumerate(zip(groups, sources)):
        if _wants_cathar(mode, group, rate, tape):
            _queue_group_cathar(worker, (index, mode, longest), group, source)


def one_scene(mode, work_dir, original_wav, segmentation, outputs):
    """A one-scene tape that is no region: True when `_one_scene_wow` rendered it on the corrected tape (its incumbent folder holds the
    warped timeline, `two_pass_maps.write_timeline`); else the raw tape's timeline for the single pass, which reads the
    raw tape (`write_single_pass_timeline`), and False. With the wow key off nothing is read first, so the bytes stay."""
    if _one_scene_wow(mode, work_dir, original_wav, segmentation, outputs):
        return True
    write_single_pass_timeline(work_dir, original_wav)
    return False


def _one_scene_wow(mode, work_dir, original_wav, segmentation, outputs):
    """A one-scene tape with `two_pass_wow_correct`: the single pass (the incumbent render) on the wow-corrected source,
    synced and muxed as two-pass does; False (the single pass on `original_wav`) with the key off, when the correction
    left the tape as it was (no scene held wow, or it failed), or when no engine of two-pass applies (a mode other than
    APL, cathar or auto is refused before anything is read; when the corrected tape's scan picks another engine, the
    corrected copy and its time map are removed, `wow_correct.discard`). The correction keeps the scene's length, so the
    A/V length the mux corrects to is the video's as before."""
    if not config.TWO_PASS_WOW_CORRECT or mode not in (APL, CATHAR, AUTO):
        return False
    corrected = wow_correct.corrected_or_none(original_wav, work_dir, segmentation)
    if corrected is None:
        return False
    tape_engine, tape_strategy = _tape_scan(mode, corrected)
    if tape_engine not in (APL, CATHAR):
        wow_correct.discard(corrected, original_wav)
        return False
    log_msg("  [Two-pass] One scene, wow corrected: the single pass runs on the corrected tape.")
    incumbent = render_incumbent(corrected, Path(work_dir) / "two_pass", tape_engine, tape_strategy, outputs[2])
    _mux(work_dir, corrected, incumbent.path, incumbent.strategy.get("sync_method"), outputs)
    return True


def _applies(mode, tape_engine):
    """Whether pass 2 can render groups: an engine of two-pass, and in auto the per-scene switch on. In auto with the
    switch off two-pass is skipped with a WARNING, so the tape takes the single pass by name, not silently."""
    if tape_engine not in (APL, CATHAR):
        return False
    if mode == AUTO and not config.TWO_PASS_ENGINE_PER_SCENE:
        log_msg(
            "  [Two-pass] WARNING: two_pass_engine_per_scene is off in auto, so two-pass is skipped; the tape takes the single pass.",
            level="WARNING",
        )
        return False
    return True


def _pass_two(mode, segmentation, original_wav, folder, tape, early=None):
    """`_gated_groups`, or the incumbent it starts from when a render, the stitch or the blend fails recoverably."""
    try:
        return _gated_groups(mode, segmentation, original_wav, folder, tape, early)
    except Exception as exc:
        return two_pass_fallback.whole_tape("pass 2", exc, tape[1], folder)


def _gated_groups(mode, segmentation, original_wav, folder, tape, early):
    """`(restored, sync_method)`: the groups gated against the incumbent, or the incumbent when they cannot render."""
    tape_engine, incumbent = tape
    groups = early["groups"] if early else group_scenes(segmentation.scenes)
    rate = segmentation.rate
    sources = None if early is None else early["sources"]
    held = (mode, groups, original_wav, folder, rate, segmentation.events, tape_engine, incumbent, sources)
    if not _render_groups(*held):
        log_msg("  [Two-pass] No engine for a group: muxing the incumbent render (the single pass).")
        return incumbent.path, incumbent.strategy.get("sync_method")
    (folder / "groups.json").write_text(json.dumps([{"key": list(g.key), "engine": g.engine} for g in groups]), encoding="utf-8")
    return _restored(groups, incumbent, original_wav, folder, rate), _sync_method(groups)
