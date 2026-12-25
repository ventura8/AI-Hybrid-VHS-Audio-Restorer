"""The whole-tape hiss context each file of an incumbent gate is judged on (`two_pass_gate_tape_context`).

A group's file alone can leave the ear's hiss anchor unread (tape 004's group 6), and a render with audible hiss under
the speech then won a gate that read no hiss. Every file of a gate is therefore read on the tape the renders were made
from (`Incumbent.original`, already corrected for wow), at the volume a listener sets for the tape it ships in: the
incumbent, whose level every chosen render is brought to (`two_pass.apply_choice`). A planned version's own whole-tape
level is not used: with it 5 dB hotter outside tape 004's group 6, the same shipped samples read 1.6 dB less hissy there
and won against themselves (2026-12-24).

The tape's context can also leave a guard unread that the group's own file reads: on tape 016's first scene (0-82 s)
the pump, both kept-highs readings and the islands. A guard nobody read cannot refuse, so `own_passes` reads such a group
once more on its own file and drops a version that trips there. It only ever refuses more.
"""

import math

from . import config as cfg
from .ear import judge, judge_tape
from .two_pass_stitch import level_gain
from .utils import log_msg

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


def unread_guards(verdict):
    """The guards `verdict` holds no reading of."""
    keys = dict.fromkeys([*judge.GUARDS, *judge.move_guards()])
    return [key for key in keys if verdict.readings.get(key) is None]


def _refused_of(tripped):
    return {name: keys for name, keys in tripped.items() if keys}


def _kept_of(clean, refused):
    return {name: verdict for name, verdict in clean.items() if name not in refused}


def own_split(source, files, verdicts, clean, tapes):
    """`(clean, refused)`: `clean` without the versions that trip a guard on the files' own context, and `{name: keys}`
    for the versions so refused. Read only when `tapes` leaves a guard unread on the incumbent; a version already
    refused is not read again."""
    if not tapes or not unread_guards(verdicts[INCUMBENT]):
        return clean, {}
    tripped = _own_trips(source, files, _standing(verdicts[INCUMBENT], clean))
    _log_own(tripped)
    refused = _refused_of(tripped)
    return _kept_of(clean, refused), refused


def own_passes(source, files, verdicts, clean, tapes):
    """`clean` (`{name: Verdict}`) without the versions that trip a guard on the files' own context (`own_split`)."""
    return own_split(source, files, verdicts, clean, tapes)[0]


def _standing(held, clean):
    """The names of `clean` that trip no guard against `held` on the tape's context."""
    return [name for name, verdict in clean.items() if not judge.guard_trips(held, verdict)]


def _own_trips(source, files, names):
    """`{name: guards tripped}` of `names` against the incumbent, every file read on its own; empty without names."""
    if not names:
        return {}
    from .two_pass_parallel import judge_named

    own = judge_named(source, files, [INCUMBENT, *names])
    return {name: judge.guard_trips(own[INCUMBENT], own[name]) for name in names}


def _log_own(tripped):
    shown = [f"{name} {', '.join(key.split('.', 1)[0] for key in keys)}" for name, keys in tripped.items() if keys]
    if shown:
        log_msg(f"    [Two-pass] Own-context check (the tape's leaves a guard unread): refused {'; '.join(shown)}")


def cluster_tapes(incumbent, names):
    """`tapes` of a cluster's joined files, whose members stand at their shipped level already (`cluster_gains`)."""
    return {name: judge_tape.side(incumbent.original, incumbent.path) for name in names} if _on(incumbent) else {}


def cluster_gains(incumbent, spans, paths):
    """The gain each member's `paths` entry ships at beside its incumbent span; ones with the key off, as v1.5.1 joined."""
    return [level_gain(span, path) if _on(incumbent) else 1.0 for span, path in zip(spans, paths)]
