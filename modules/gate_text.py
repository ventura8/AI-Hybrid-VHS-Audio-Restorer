"""Log text of the two-pass incumbent gates (`two_pass.gate`, `two_pass_cluster.judge_cluster`).

A verdict reads as its name and distance; a candidate that lost the gate also names why: the bound guards it
trips, the move guards it moves worse than the incumbent, or `tie` when it reads lower inside the tie band.
The patterns that read those lines back (`scripts/report_two_pass_confirmation.py`) sit here beside the formatter, so
the two cannot drift: `GATE_LINE` is one incumbent gate's log line, `GATE_ENTRY` one candidate's text in it (a v1.5.0
log's `trips <n>` count included).
"""

import math
import re

GATE_LINE = re.compile(r"\[Two-pass\] Incumbent gate: (\S+) \((.*)\)")
GATE_ENTRY = re.compile(r"(\S+) (unread|-?[\d.]+)(?: (trips|moved) (\S+)| (tie))?$")


def verdict_text(name, verdict):
    """`name`, its distance (or `unread`) and how many bound guards it trips."""
    distance = "unread" if verdict.distance is None else f"{verdict.distance:.2f}"
    return f"{name} {distance}" + (f" trips {len(verdict.trips)}" if verdict.trips else "")


def reading_names(keys):
    """The reading names of `keys` (`hiss_pump_db.output.median` -> `hiss_pump_db`), comma-joined."""
    return ",".join(key.split(".", 1)[0] for key in keys)


def gate_text(name, verdict, held, choice):
    """A gate candidate's distance and why it lost to the incumbent `held`. Nothing for the pick or an unread render."""
    distance = "unread" if verdict.distance is None else f"{verdict.distance:.2f}"
    return f"{name} {distance}" + ("" if name == choice or verdict.distance is None else gate_reason(verdict, held))


def gate_reason(verdict, held):
    """The reason text of a read candidate that lost the gate to `held` (empty when it simply read higher)."""
    from .ear import judge

    if verdict.trips:
        return f" trips {reading_names(verdict.trips)}"
    moved = judge.moved_worse(held, verdict)
    if moved:
        return f" moved {reading_names(moved)}"
    return " tie" if held.distance is not None and verdict.distance < held.distance else ""


# One line after an incumbent gate's: per read candidate, each guard it reads worse than the incumbent (or lost), as
# `reading:incumbent>candidate/max_move/bound` (`-` for no max_move, no bound or an unread value), candidates split by
# "; ". Log text only: the gate's decision is made before it is written.
GATE_DELTAS = re.compile(r"\[Two-pass\] Gate deltas: (.*)$")
DELTA_ENTRY = re.compile(r"([^:,]+):(\S+?)>(\S+?)/(\S+?)/(\S+)$")


def deltas_text(verdicts, held):
    """The `Gate deltas:` text of the read candidates in `verdicts` against the incumbent `held`; empty when none moved."""
    parts = [_candidate_deltas(name, verdict, held) for name, verdict in verdicts.items() if verdict.distance is not None]
    return "; ".join(part for part in parts if part)


def _candidate_deltas(name, verdict, held):
    entries = [_delta(key, held.readings.get(key), verdict.readings.get(key), rule) for key, rule in _rules().items()]
    entries = [entry for entry in entries if entry]
    return f"{name}=" + ",".join(entries) if entries else ""


def _rules():
    """`{reading: (worse, max_move or None, bound or None)}`: the move guards, then the bound guards they lack."""
    from .ear import judge

    rules = dict(judge.MOVE_GUARDS)
    rules.update({key: (worse, None, bound) for key, (worse, bound) in judge.GUARDS.items() if key not in rules})
    return rules


def _delta(key, held, moved, rule):
    """`reading:held>moved/max/bound` when `moved` is worse than `held` (or lost while `held` was read)."""
    worse, max_move, bound = rule
    if not _shown(held, moved, worse):
        return ""
    return f"{key.split('.', 1)[0]}:{_num(held)}>{_num(moved)}/{_num(max_move)}/{_num(bound)}"


def _shown(held, moved, worse):
    """Whether a guard's pair goes in the deltas line: one side unread but not both, or a move the worse way."""
    if not (_read(held) and _read(moved)):
        return _read(held) or _read(moved)
    return (moved - held) * (1.0 if worse == "up" else -1.0) > 0.0


def _read(value):
    return value is not None and math.isfinite(value)


def _num(value):
    return f"{value:.2f}" if _read(value) else "-"


def read_deltas(text):
    """`{name: {reading: (held, moved, max_move, bound)}}` from a `Gate deltas:` text (None for each `-`)."""
    found = {}
    for part in filter(None, (piece.strip() for piece in text.split("; "))):
        name, _, body = part.partition("=")
        found[name] = dict(_parsed(entry) for entry in body.split(",") if DELTA_ENTRY.match(entry))
    return found


def _parsed(entry):
    match = DELTA_ENTRY.match(entry)
    return match.group(1), tuple(None if value == "-" else float(value) for value in match.groups()[1:])
