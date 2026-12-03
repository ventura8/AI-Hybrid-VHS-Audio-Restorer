"""The incumbent gate's whole-file check (`two_pass_gate_whole_file_check`, off until the ear confirms it).

Since v1.5.1 the ear reads a group's window centred and untrimmed, and the `max_move` rule refuses group renders that
v1.5.0 shipped: on tempo-video G1 `hiss_prog_excess_db` moved past 0.4 and on genshin G4 `balance_top_db` past 0.25,
while on the whole tape the refused pick read the same on those guards and better elsewhere (tempo's pause excess
0.37 against 1.78). A group whose only failure is such a move is provisional: its best such render is stitched into
the incumbent with the stitch's own crossfade (`two_pass.stitch_into`), the tripped guards are read again on the whole
stitched tape against the whole incumbent, and the render ships only if none still moves past its max_move or its
bound there. A real move still refuses, so a loop cannot creep through it. One whole-file read per provisional group;
the whole incumbent's verdict is read once per tape and kept on the incumbent.
"""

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
    provisional = _provisional(held, verdicts) if choice == INCUMBENT and _wanted(incumbent) else None
    if provisional is None:
        return choice
    name, keys = provisional
    stitched = stitch_into(group, name, span, incumbent, rate)
    return name if _whole_passes(name, keys, incumbent, stitched) else INCUMBENT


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


@timed("whole-file stitch")
def stitch_into(group, name, span, incumbent, rate):
    """The incumbent with `group`'s scenes taken from its `name` render (level-matched to `span`), crossfaded at each
    seam as the final stitch does, in `whole_<name>.wav` beside the group's renders."""
    from . import two_pass

    total = sf.info(str(incumbent.original)).frames
    chosen = replace(group, engine=name, gain=two_pass.level_gain(span, group.renders[name]))
    rest = two_pass.Group(("rest",), [], engine=INCUMBENT, renders={INCUMBENT: incumbent.path})
    for start, stop in uncovered(group.scenes, total):
        rest.scenes.append(SimpleNamespace(start=start, stop=stop))
        rest.pieces.append((start, stop, start))
    groups = [chosen, rest] if rest.scenes else [chosen]
    return two_pass.stitch(groups, rate, total, Path(span).parent / f"whole_{name}.wav", two_pass.two_pass_switch.pad_samples(rate))


def uncovered(scenes, total):
    """The `(start, stop)` spans of `[0, total)` no scene of `scenes` covers, in order."""
    spans, cursor = [], 0
    for scene in sorted(scenes, key=lambda item: item.start):
        if scene.start > cursor:
            spans.append((cursor, scene.start))
        cursor = max(cursor, scene.stop)
    return spans + [(cursor, total)] if cursor < total else spans
