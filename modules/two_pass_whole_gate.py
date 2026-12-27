"""The incumbent gate's whole-file check (`two_pass_gate_whole_file_check`, off until the ear confirms it).

Since v1.5.1 the ear reads a group's window centred and untrimmed, and the `max_move` rule refuses group renders that
v1.5.0 shipped: on tempo-video G1 `hiss_prog_excess_db` moved past 0.4 and on genshin G4 `balance_top_db` past 0.25,
while on the whole tape the refused pick read the same on those guards and better elsewhere (tempo's pause excess
0.37 against 1.78). A group whose only failure is such a move is provisional: its best such render is stitched into
the incumbent with the stitch's own crossfade (`two_pass.stitch_into`), the tripped guards are read again on the whole
stitched tape against the whole incumbent, and the render ships only if none still moves past its max_move or its
bound there. A real move still refuses, so a loop cannot creep through it. One whole-file read per provisional group;
the whole incumbent's verdict is read once per tape and kept on the incumbent.

With `two_pass_gate_whole_file_cumulative` a long group's pick, its gate win or else its provisional render, is held
(the gate keeps the incumbent for now) and `resolve` reads the held picks once every group is gated: best distance
first, an unread distance last, ties by group number (so the order and the output are deterministic). Each is
stitched into the running result (the incumbent, the cluster gate's short-group wins, and every held pick already
accepted) and refused when any `MOVE_GUARDS` reading there moves worse than max_move against the whole incumbent,
bound or not. Per group the check saw at most 0.38 dB of pump on Gold 014 while twelve kept groups added up to 6.48.
One whole-file read per held pick; each stitch is deleted once judged.

In the planned set (`two_pass_region_select` with `two_pass_gate_strict`) `settle` judges what ships: every chosen
region blended into the incumbent, read once on the whole tape against the whole incumbent. While a guard trips there,
the region with the lowest gate margin steps down to its next version that won its own gate, or to the incumbent after
the last one, and the tape is read again, so regions that each passed alone cannot add up to a tape that does not.
"""

import gc
import math
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import soundfile as sf

from . import config as cfg
from .ear import judge
from .two_pass_timing import timed
from .utils import log_msg

INCUMBENT = "incumbent"


def recheck(choice, group, judged, held_span, rate):
    """`choice` of the incumbent gate, or the render the whole-file check lets through when the gate kept the incumbent.
    `judged` is `(held, verdicts)`, the group-window verdicts; `held_span` is `(span, incumbent)`."""
    held, verdicts = judged
    span, incumbent = held_span
    if _cumulative(incumbent):
        return _hold_pick(choice, group, judged, span, incumbent)
    provisional = _provisional(held, verdicts) if choice == INCUMBENT and _wanted(incumbent) else None
    if provisional is None:
        return choice
    return _check(group, provisional, span, incumbent, rate)


def _cumulative(incumbent):
    return cfg.TWO_PASS_GATE_WHOLE_FILE_CUMULATIVE and _wanted(incumbent)


def _hold_pick(choice, group, judged, span, incumbent):
    """The gate's own win, else the provisional render, held for `resolve`; the incumbent when there is neither."""
    held, verdicts = judged
    if choice == INCUMBENT:
        provisional = _provisional(held, verdicts)
        choice = provisional[0] if provisional else INCUMBENT
    return INCUMBENT if choice == INCUMBENT else _hold(group, choice, verdicts, span, incumbent)


def _check(group, provisional, span, incumbent, rate):
    """The provisional `(name, keys)` render stitched alone into the incumbent, kept unless a key still trips."""
    name, keys = provisional
    stitched = Path(stitch_into(group, name, span, incumbent, rate))
    try:
        return name if _whole_passes(name, keys, incumbent, stitched) else INCUMBENT
    finally:
        _remove_stitch(stitched)
        _remove_stitch(stitched.with_name(f"{stitched.stem}_base.wav"))


def _hold(group, name, verdicts, span, incumbent):
    """The group keeps the incumbent for now; its `name` render (a gate win or a provisional one) waits for `resolve`."""
    incumbent.deferred.append((verdicts[name].distance, group.number, group, name, span))
    return INCUMBENT


def _wanted(incumbent):
    return cfg.TWO_PASS_GATE_WHOLE_FILE_CHECK and incumbent.original is not None


def _provisional(held, verdicts):
    """`(name, tripped keys)` of the provisional render closest to what the user accepted, or None."""
    tripped = {name: judge.provisional_trips(held, verdict) for name, verdict in verdicts.items()}
    tripped = {name: keys for name, keys in tripped.items() if keys}
    if not tripped:
        return None
    name = min(tripped, key=lambda key: verdicts[key].distance)
    return name, tripped[name]


@timed("whole-file check")
def _whole_passes(name, keys, incumbent, stitched):
    """Whether `stitched` trips none of `keys` against the whole incumbent; logs the readings before and after."""
    whole_held = whole_incumbent(incumbent)
    whole = judge.judge(incumbent.original, stitched)
    still = judge.still_trips(whole_held, whole, keys)
    verdict = "refused" if still else "kept"
    log_msg(f"    [Two-pass] Whole-file check of {name}: {verdict} ({guard_values(keys, whole_held, whole)})")
    return not still


def guard_values(keys, held, moved):
    """`reading held -> moved` for each of `keys`."""
    return ", ".join(f"{key.split('.', 1)[0]} {_num(held.readings.get(key))} -> {_num(moved.readings.get(key))}" for key in keys)


def _num(value):
    return "n/a" if value is None else f"{float(value):.2f}"


def whole_incumbent(incumbent):
    """The whole incumbent's verdict against the tape, read once and kept on the incumbent."""
    if incumbent.whole_verdict is None:
        incumbent.whole_verdict = judge.judge(incumbent.original, incumbent.path)
    return incumbent.whole_verdict


def resolve(groups, incumbent, rate):
    """The held picks (the long groups' gate wins, else their provisional renders), best distance first, each kept
    only if the running result stays within every guard's max_move of the whole incumbent; `groups` are the tape's
    groups (their gate choices already applied). The held list is cleared even when a read fails."""
    if incumbent is None:
        return
    try:
        for _distance, _number, group, name, span in sorted(incumbent.deferred, key=_order):
            _resolve_one(groups, group, (name, span), incumbent, rate)
    finally:
        incumbent.deferred.clear()


def _resolve_one(groups, group, pick, incumbent, rate):
    if _cumulative_passes(groups, group, pick, incumbent, rate):
        _accept(group, *pick, incumbent)


def remember(incumbent, group, judged, span, clean=()):
    """Keeps each candidate's gate margin, the incumbent `span` of `group` and the versions among `clean` (those no
    check refused) that `group` holds and that beat the incumbent on their own, for `settle`; `judged` is
    `(held, verdicts)`."""
    if incumbent is not None:
        held, verdicts = judged
        incumbent.margins[id(group)] = ({name: judge.margin_over(held, verdict) for name, verdict in verdicts.items()}, span)
        incumbent.winners[id(group)] = _own_winners(group, held, verdicts, clean)


def _own_winners(group, held, verdicts, clean):
    """The versions among `clean` that `group` holds and that beat `held` on their own."""
    return {name for name in clean if name in group.renders and judge.prefer_over(held, {name: verdicts[name]}) == name}


def _settles(incumbent):
    planned = cfg.TWO_PASS_REGION_SELECT and cfg.TWO_PASS_GATE_STRICT
    return planned and getattr(incumbent, "original", None) is not None


def settle(groups, incumbent, rate):
    """The blended tape against the whole incumbent; the lowest-margin region steps down until no guard trips."""
    chosen = _regions(groups) if _settles(incumbent) else []
    while chosen and _blend_trips(chosen, incumbent, rate):
        weakest = min(chosen, key=lambda group: (_margin_of(group, incumbent), group.number))
        _step_down(weakest, incumbent)
        chosen = _regions(chosen)


def _step_down(group, incumbent):
    """`group` on its next-best version that won its own gate, the incumbent when none is left."""
    name = _next_best(group, incumbent)
    where = "back to the incumbent" if name == INCUMBENT else f"to its next-best version, {name}"
    log_msg(f"    [Two-pass] Whole-tape check: G{group.number} {group.engine} goes {where} (lowest margin).")
    _accept(group, name, incumbent.margins[id(group)][1], incumbent)


def _next_best(group, incumbent):
    """The winner with the highest gate margin under the present choice's; each step goes down, so the steps end."""
    margins, _span = incumbent.margins[id(group)]
    present = _margin_of(group, incumbent)
    below = [name for name in sorted(incumbent.winners.get(id(group), ())) if name in group.renders and margins[name] < present]
    return max(below, key=margins.get, default=INCUMBENT)


def _regions(groups):
    return [group for group in groups if group.engine != INCUMBENT]


def _margin_of(group, incumbent):
    """The chosen render's gate margin; an unread one is the lowest."""
    margin = incumbent.margins[id(group)][0].get(group.engine)
    return -math.inf if margin is None or math.isnan(margin) else margin


@timed("whole-file check")
def _blend_trips(chosen, incumbent, rate):
    """The guards the blend of `chosen` trips on the whole tape; logs them."""
    whole_held = whole_incumbent(incumbent)
    out = Path(incumbent.path).parent / "whole_blend.wav"
    incumbent.checked = None
    try:
        blend = stitch_groups(chosen, incumbent, rate, out)
        whole = judge.judge(incumbent.original, blend)
        tripped = judge.guard_trips(whole_held, whole)
        if not tripped and _ships(chosen):
            incumbent.checked = (_picks(chosen), Path(blend))
    finally:
        _remove_stitch(out.with_name(f"{out.stem}_base.wav"))
        if incumbent.checked is None:
            _remove_stitch(out)
    _log_blend(len(chosen), tripped, whole_held, whole)
    return tripped


def _log_blend(regions, tripped, whole_held, whole):
    verdict, shown = ("refused", tripped) if tripped else ("kept", sorted(judge.move_guards()))
    log_msg(f"    [Two-pass] Whole-tape check of {regions} region(s): {verdict} ({guard_values(shown, whole_held, whole)})")


def _ships(chosen):
    """Whether the final stitch of `chosen` over the incumbent is the blend the check wrote: every pick is blended."""
    from .two_pass_switch import is_blended

    return all(is_blended(group) for group in chosen)


def _picks(chosen):
    """What a blend is made of: each region's group, version and level."""
    return {(id(group), group.engine, group.gain) for group in chosen}


def checked_blend(groups, incumbent):
    """The whole-tape check's blend when it holds exactly the regions `groups` ship; else None, and they are stitched."""
    if getattr(incumbent, "checked", None) is None:
        return None
    picks, path = incumbent.checked
    return path if picks == _picks(_regions(groups)) and path.is_file() else None


def ready_render(groups, incumbent):
    """The render the tape ships that already exists: the incumbent when every group kept it, or the blend the
    whole-tape check passed; None when the winners are still to be stitched."""
    if not _regions(groups):
        log_msg("  [Two-pass] Every group keeps the single pass: muxing the incumbent render.")
        return incumbent.path
    checked = checked_blend(groups, incumbent)
    if checked is not None:
        log_msg("  [Two-pass] The blend the whole-tape check passed ships as it is.")
    return checked


def is_held(group, incumbent):
    """Whether `group`'s pick waits for the cumulative check."""
    return incumbent is not None and any(item[2] is group for item in incumbent.deferred)


def _order(item):
    """Best distance first, an unread (None or NaN) distance last, ties by group number."""
    distance, number = item[:2]
    unread = distance is None or math.isnan(float(distance))
    return (unread, 0.0 if unread else float(distance), number)


def _accept(group, name, span, incumbent):
    from . import two_pass

    two_pass.apply_choice(group, name, span, incumbent)


@timed("whole-file check")
def _cumulative_passes(groups, group, pick, incumbent, rate):
    """Whether the running result with `group` on `pick` (`(name, span)`) moves no guard worse than max_move."""
    name, span = pick
    whole_held = whole_incumbent(incumbent)
    accepted = [other for other in groups if other is not group and other.engine != INCUMBENT]
    out = Path(span).parent / f"cumulative_{name}.wav"
    try:
        stitched = stitch_groups([*accepted, _chosen(group, name, span)], incumbent, rate, out)
        whole = judge.judge(incumbent.original, stitched)
    finally:
        _remove_stitch(out)
        _remove_stitch(out.with_name(f"{out.stem}_base.wav"))
    moved = judge.moved_worse(whole_held, whole)
    _log_cumulative(f"G{group.number} {name}", moved, whole_held, whole)
    return not moved


def _remove_stitch(path, attempts=5, delay_s=0.2):
    """Deletes a cumulative stitch, retrying briefly for the handles Windows releases late; a WARNING, never an error,
    when it stays (it must not fail the tape or mask the judge's own exception)."""
    gc.collect()
    for attempt in range(attempts):
        try:
            Path(path).unlink(missing_ok=True)
            return True
        except OSError:
            time.sleep(delay_s * (attempt + 1))
    log_msg(f"    [Warning] Could not remove the cumulative stitch {path}; it goes with the work directory.", level="WARNING")
    return False


def _log_cumulative(name, moved, held, whole):
    """The cumulative check's line: the guards that moved past max_move when refused, every guard when kept."""
    verdict = "refused" if moved else "kept"
    shown = moved or sorted(judge.move_guards())
    log_msg(f"    [Two-pass] Cumulative whole-file check of {name}: {verdict} ({guard_values(shown, held, whole)})")


def _chosen(group, name, span):
    from . import two_pass

    return replace(group, engine=name, gain=two_pass.level_gain(span, group.renders[name]))


def stitch_into(group, name, span, incumbent, rate):
    """The incumbent with `group`'s scenes taken from its `name` render (level-matched to `span`), crossfaded at each
    seam as the final stitch does, in `whole_<name>.wav` beside the group's renders."""
    return stitch_groups([_chosen(group, name, span)], incumbent, rate, Path(span).parent / f"whole_{name}.wav")


@timed("whole-file stitch")
def stitch_groups(chosen, incumbent, rate, out):
    """The incumbent with each of `chosen`'s scenes taken from its group's chosen render, into `out`: blended in the gain
    domain when a pick is a `switch_`/`region_` render (`two_pass_switch.restore_blended`), as the tape ships, else
    stitched."""
    from . import two_pass

    total = sf.info(str(incumbent.original)).frames
    # Scenes end on complete analysis rows. The delivery stitch extends the last real scene through the partial row.
    hop = max(1, round(cfg.TWO_PASS_HOP_MS / 1000.0 * rate))
    rest = _rest(chosen, incumbent, total - total % hop)
    groups = [*chosen, rest] if rest.scenes else list(chosen)
    # Delivery groups are ordered by first appearance. The first one's render sets the stitch rate.
    groups.sort(key=lambda group: group.scenes[0].start)
    out = Path(out)
    blended = two_pass.two_pass_switch.restore_blended(groups, incumbent, out.parent, rate, total, (f"{out.stem}_base.wav", out.name))
    if blended is not None:
        return blended
    return two_pass.stitch(groups, rate, total, out, two_pass.two_pass_switch.pad_samples(rate))


def _rest(chosen, incumbent, total):
    """The incumbent over every span no group of `chosen` covers, as one group."""
    from . import two_pass

    rest = two_pass.Group(("rest",), [], engine=INCUMBENT, renders={INCUMBENT: incumbent.path})
    for start, stop in uncovered([scene for group in chosen for scene in group.scenes], total):
        rest.scenes.append(SimpleNamespace(start=start, stop=stop))
        rest.pieces.append((start, stop, start))
    return rest


def uncovered(scenes, total):
    """The `(start, stop)` spans of `[0, total)` no scene of `scenes` covers, in order."""
    spans, cursor = [], 0
    for scene in sorted(scenes, key=lambda item: item.start):
        if scene.start > cursor:
            spans.append((cursor, scene.start))
        cursor = max(cursor, scene.stop)
    return spans + [(cursor, total)] if cursor < total else spans
