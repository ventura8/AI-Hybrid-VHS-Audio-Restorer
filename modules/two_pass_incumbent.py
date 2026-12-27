"""Two-pass incumbent gate (`modules/two_pass.py`): the single pass rendered on the whole tape, cut at each group's
pieces, and each group keeping that span unless the ear prefers one of its own renders (alone or with its cluster).

`modules.two_pass` re-exports every name here and keeps the scan, the render and the level gain this module calls
through it.
"""

from dataclasses import dataclass, field
from pathlib import Path

import soundfile as sf

from . import config as cfg
from . import (
    stage_cache,
    two_pass_cathar_auto,
    two_pass_cluster,
    two_pass_fallback,
    two_pass_gate_context,
    two_pass_parallel,
    two_pass_switch,
    two_pass_whole_gate,
)
from .ear import defect_damage, defect_residual, judge
from .gate_text import HELD_GATE, deltas_text, gate_text, verdict_text
from .two_pass_group_presets import configured_model_stamps
from .two_pass_maps import with_incumbent_maps, write_timeline
from .two_pass_stamps import config_digest, fingerprint, fresh_dir
from .two_pass_stitch import cut_incumbent
from .two_pass_timing import timed
from .utils import log_msg

INCUMBENT = "incumbent"


def _tp():
    """`modules.two_pass`, imported late: it imports this module (and its names stay the ones tests patch)."""
    from . import two_pass

    return two_pass


@timed("cluster gates")
def _gate_short(groups, original, incumbent, rate):
    """The short groups left pending, judged with their cluster-mates (`two_pass_cluster`), each taking the choice;
    then the provisional groups the cumulative whole-file check held (`two_pass_whole_gate.resolve`), and the blended
    tape judged once as a whole (`two_pass_whole_gate.settle`)."""
    pending = [group for group in groups if group.pending]
    clusters = two_pass_cluster.clusters(pending).values()
    jobs = [(members, _cluster_thunk(members, original, incumbent, rate)) for members in clusters]
    two_pass_parallel.judge_groups(jobs)
    two_pass_whole_gate.resolve(groups, incumbent, rate)
    two_pass_fallback.held_whole_check(groups, lambda: two_pass_whole_gate.settle(groups, incumbent, rate))


def _cluster_thunk(members, original, incumbent, rate):
    """The gate of one cluster, as a thunk `judge_groups` can run."""
    return lambda m=members: _gate_cluster(m, original, incumbent, rate)


def _gate_cluster(members, original, incumbent, rate):
    """One cluster's short groups judged together; each takes the shared choice (the incumbent without its render)."""
    spans = [cut_incumbent(incumbent.path, m, m.source.parent / "incumbent.wav", rate) for m in members]
    choice = two_pass_cluster.judge_cluster(members, spans, original, incumbent.path, rate, incumbent)
    for member, span in zip(members, spans):
        apply_choice(member, choice, span, incumbent)
        member.pending = False


@dataclass
class Incumbent:
    """The single pass's render of the whole tape and the strategy it ran with; for the switch and the region choice
    (`modules/two_pass_switch.py`) also its engine, the tape, its folder and pre-conditioned audio, the whole-tape
    alternates and the tape-context folders learned from it."""

    path: Path
    strategy: dict
    engine: str | None = None
    original: Path | None = None
    folder: Path | None = None
    reference: Path | None = None
    alternates: dict = field(default_factory=dict)
    # `{name: wav}` of the planned hiss versions already written from `path` (`modules/planned_hiss.py`).
    planned: dict = field(default_factory=dict)
    contexts: dict = field(default_factory=dict)
    whole_verdict: object = None
    deferred: list = field(default_factory=list)
    # `{id(group): (margin, incumbent span)}` of each gated group, for the whole-tape check.
    margins: dict = field(default_factory=dict)
    # `(regions, wav)` of the blend the whole-tape check passed, which then ships (`two_pass_whole_gate.checked_blend`).
    checked: object = None
    # `{id(group): names}` of the versions that won that gate on their own, the whole-tape check's next choices.
    winners: dict = field(default_factory=dict)


@timed("incumbent render")
def render_incumbent(original, folder, engine, strategy=None, duration=None):
    """The single pass on the whole `original` with `engine`, through the same `render` path as the groups.

    In auto `strategy` is the AUTO scan's (`_tape_scan`), the one the single pass runs its engine with, so the incumbent
    is that pass exactly; without one the engine's own scan is taken, as a fixed mode's single pass does. `duration` is
    the single pass's `total_duration` (the video's, from `run`). With `two_pass_whole_repair` the strategy carries
    the tape's defect map (`two_pass_maps.with_whole_map`), so this render repairs each event at its own span (its
    prints still learn from the raw source unless `two_pass_repair_before_print` is on too); with `two_pass_notch_spans` it carries the
    tape's hum and whistle spans, so its surgical notches run only there (`modules/notch_spans.py`); with `two_pass_repair_before_print` and
    `two_pass_defect_repair` its prints learn from the repaired tape (`two_pass_maps.with_print_map`).
    """
    strategy = two_pass_cathar_auto.for_render(engine, _tp()._memo_scan(original, engine) if strategy is None else strategy)
    strategy = with_incumbent_maps(folder, original, strategy)
    frames = sf.info(str(original)).frames
    fresh_dir(folder / INCUMBENT, fingerprint(engine, strategy, frames, duration, config_digest(), *configured_model_stamps(engine)))
    write_timeline(folder, folder / INCUMBENT, [(0, frames, 0)])
    with stage_cache.filling(two_pass_switch.replayed_from(folder, engine)):
        path = _tp().render(original, folder / INCUMBENT, engine, strategy, duration)
    reference = _tp().PRECONDITIONED.get(str(Path(folder / INCUMBENT)))
    return Incumbent(path, strategy, engine, Path(original), folder / INCUMBENT, reference)


@timed("group incumbent gate")
def gate(group, source, folder, incumbent, rate):
    """The incumbent's span against the group's renders; the group keeps the span unless the ear prefers a render.

    A winning render is brought to the incumbent span's loud level, not its source's: a kept span is stitched as it is
    (gain 1), so matching the replaced ones to the single pass keeps the seams between kept and replaced groups level.
    """
    span = cut_incumbent(incumbent.path, group, folder / "incumbent.wav", rate)
    files = {INCUMBENT: span, **group.renders}
    judged_source, judged = judged_files(group, source, files, folder, rate)
    names = [INCUMBENT, *group.renders]
    tapes = two_pass_gate_context.tapes(incumbent, group.renders, span)
    verdicts_all = two_pass_parallel.judge_named(judged_source, judged, names, tapes)
    held = verdicts_all[INCUMBENT]
    verdicts = {engine: verdicts_all[engine] for engine in group.renders}
    scores = _defect_scores(group, judged_source, judged)
    clean, damaged = defect_damage.split(scores, verdicts, INCUMBENT)
    clean, own_refused = two_pass_gate_context.own_split(judged_source, judged, verdicts_all, clean, tapes)
    choice = _defect_pick(scores, (held, clean), judge.prefer_over(held, clean))
    choice = two_pass_whole_gate.recheck(choice, group, (held, clean), (span, incumbent), rate)
    two_pass_whole_gate.remember(incumbent, group, (held, verdicts), span, clean)
    _log_gate(group, incumbent, held, verdicts, (choice, damaged, own_refused))
    return apply_choice(group, choice, span, incumbent)


def _log_gate(group, incumbent, held, verdicts, outcome):
    """The incumbent line and any moved-guard deltas; `outcome` is `(choice, {name: damaged kinds}, {name: own guards})`."""
    choice, damaged, own_refused = outcome
    texts = ", ".join(
        gate_text(engine, verdict, held, choice, damaged.get(engine), own_refused.get(engine)) for engine, verdict in verdicts.items()
    )
    shown = HELD_GATE if two_pass_whole_gate.is_held(group, incumbent) else choice
    log_msg(f"    [Two-pass] Incumbent gate: {shown} ({verdict_text(INCUMBENT, held)}, {texts})")
    deltas = deltas_text(verdicts, held)
    if deltas:
        log_msg(f"    [Two-pass] Gate deltas: {deltas}")


def _defect_scores(group, source, files):
    """Reads and logs one group's defect residuals on the files the ear judged; empty with `two_pass_gate_defects` off."""
    if not defect_residual.enabled():
        return {}
    scores = defect_residual.read_many(source, files, two_pass_cluster.judged_map(group))
    log_msg("    [Two-pass] Defect residuals: " + ", ".join(defect_residual.summary(name, score) for name, score in scores.items()))
    return scores


def _defect_pick(scores, judged, choice):
    """A residual tie-break only when the normal ranking kept the incumbent."""
    if choice != INCUMBENT or not scores:
        return choice
    held, verdicts = judged
    tied = judge.ties_over(held, verdicts)
    picked = defect_residual.choose(scores[INCUMBENT], {name: scores[name] for name in tied})
    return picked or INCUMBENT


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
    group.engine, group.gain = choice, _tp().level_gain(span, group.renders[choice])
    return choice
