"""The whole-tape hiss context each file of an incumbent gate is judged on (`two_pass_gate_tape_context`).

A group's file alone can leave the ear's hiss anchor unread (tape 004's group 6), and a render with audible hiss under
the speech then won a gate that read no hiss. Every file of a gate is therefore read on the tape the renders were made
from (`Incumbent.original`, already corrected for wow) and on its own whole output's loud level: the incumbent's, or
the planned whole-tape version's a region was cut from. A group render has no whole output of its own; it ships at the
incumbent span's level, so it takes the incumbent's level less that gain.
"""

import math

from . import config as cfg
from .ear import judge_tape
from .two_pass_stitch import level_gain

INCUMBENT = "incumbent"


def tapes(incumbent, renders, span):
    """`{name: judge_tape.TapeSide}` for the incumbent and each of `renders` (`{name: path}`), `span` being the
    incumbent's cut; empty (each file read on its own) with the key off or without the tape."""
    if not cfg.TWO_PASS_GATE_TAPE_CONTEXT or incumbent is None or incumbent.original is None:
        return {}
    wholes = whole_files(incumbent)
    return {name: _side(incumbent, wholes.get(name), path, span) for name, path in {INCUMBENT: span, **renders}.items()}


def whole_files(incumbent):
    """`{render name: whole-tape file}`: the incumbent and each planned version, under its gate name."""
    from . import two_pass_switch

    names = {two_pass_switch.region_key(name): wav for name, wav in incumbent.alternates.items()}
    return {INCUMBENT: incumbent.path, **names}


def _side(incumbent, whole, path, span):
    if whole is not None:
        return judge_tape.side(incumbent.original, whole)
    return judge_tape.side(incumbent.original, incumbent.path, -20.0 * math.log10(level_gain(span, path)))


def cluster_tapes(incumbent, members, spans, names):
    """`tapes` of a cluster's joined files: each candidate through the first member that rendered it."""
    found = {}
    for name in names:
        member, span = _renderer(members, spans, name)
        found.update({name: side for key, side in tapes(incumbent, {name: member.renders.get(name, span)}, span).items() if key == name})
    return found


def _renderer(members, spans, name):
    """The first `(member, span)` with a `name` render, else the first member."""
    pairs = list(zip(members, spans))
    return next((pair for pair in pairs if name in pair[0].renders), pairs[0])
