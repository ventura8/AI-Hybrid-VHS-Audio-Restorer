"""The whole-tape hiss context each file of an incumbent gate is judged on (`two_pass_gate_tape_context`).

A group's file alone can leave the ear's hiss anchor unread (tape 004's group 6), and a render with audible hiss under
the speech then won a gate that read no hiss. Every file of a gate is therefore read on the tape the renders were made
from (`Incumbent.original`, already corrected for wow), at the volume a listener sets for the tape it ships in: the
incumbent, whose level every chosen render is brought to (`two_pass.apply_choice`). A planned version's own whole-tape
level is not used: with it 5 dB hotter outside tape 004's group 6, the same shipped samples read 1.6 dB less hissy there
and won against themselves (2026-12-24).
"""

import math

from . import config as cfg
from .ear import judge_tape
from .two_pass_stitch import level_gain

INCUMBENT = "incumbent"


def _on(incumbent):
    return cfg.TWO_PASS_GATE_TAPE_CONTEXT and incumbent is not None and incumbent.original is not None


def tapes(incumbent, renders, span):
    """`{name: judge_tape.TapeSide}` for the incumbent and each of `renders` (`{name: path}`), `span` being the
    incumbent's cut; empty (each file read on its own) with the key off or without the tape."""
    if not _on(incumbent):
        return {}
    gains = {INCUMBENT: 1.0, **{name: level_gain(span, path) for name, path in renders.items()}}
    return {name: judge_tape.side(incumbent.original, incumbent.path, -20.0 * math.log10(gain)) for name, gain in gains.items()}


def cluster_tapes(incumbent, names):
    """`tapes` of a cluster's joined files, whose members stand at their shipped level already (`cluster_gains`)."""
    return {name: judge_tape.side(incumbent.original, incumbent.path) for name in names} if _on(incumbent) else {}


def cluster_gains(incumbent, spans, paths):
    """The gain each member's `paths` entry ships at beside its incumbent span; ones with the key off, as v1.5.1 joined."""
    return [level_gain(span, path) if _on(incumbent) else 1.0 for span, path in zip(spans, paths)]
