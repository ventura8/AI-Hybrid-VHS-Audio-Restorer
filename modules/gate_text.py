"""Log text of the two-pass incumbent gates (`two_pass.gate`, `two_pass_cluster.judge_cluster`).

A verdict reads as its name and distance; a candidate that lost the gate also names why: the bound guards it
trips, the move guards it moves worse than the incumbent, or `tie` when it reads lower inside the tie band.
The patterns that read those lines back (`scripts/report_two_pass_confirmation.py`) sit here beside the formatter, so
the two cannot drift: `GATE_LINE` is one incumbent gate's log line, `GATE_ENTRY` one candidate's text in it (a v1.5.0
log's `trips <n>` count included).
"""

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
