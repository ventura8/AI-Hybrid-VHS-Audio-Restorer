"""Log text of the two-pass incumbent gates (`two_pass.gate`, `two_pass_cluster.judge_cluster`).

A verdict reads as its name and distance; a candidate that lost the gate also names why: the bound guards it
trips, the move guards it moves worse than the incumbent, or `tie` when it reads lower inside the tie band.
The patterns that read those lines back (`scripts/report_two_pass_confirmation.py`) sit here beside the formatter, so
the two cannot drift: `GATE_LINE` is one incumbent gate's log line, `GATE_ENTRY` one candidate's text in it (a v1.5.0
log's `trips <n>` count included). `EAR_PICK` is the auto engine pick's line; since v1.5.1 it ends in
` replay {json}` (`pick_replay_text`), each engine's music flag, trip names, distance and ranked readings, which
`parse_ear_pick` reads back so `judge.prefer` can re-run the pick.
"""

import json
import math
import re

GATE_LINE = re.compile(r"\[Two-pass\] Incumbent gate: (\S+) \((.*)\)")
EAR_PICK = re.compile(r"\[Two-pass\] Ear pick: (\S+) \(rule (\S+); (.*?)\)(?: replay (\{.*\}))?\s*$")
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


def pick_replay_text(verdicts, ranked):
    """` replay {json}`: per engine its music flag, trip names, distance and the readings of `ranked` it carries.
    Strict JSON: a non-finite number is null; a value that cannot be written gives an empty record, never an error."""
    try:
        record = {str(name): _replay_entry(verdict, ranked) for name, verdict in verdicts.items()}
        return " replay " + json.dumps(record, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, AttributeError):
        return " replay {}"


def _number(value):
    """`value` as a float, None when it is None or not finite."""
    number = None if value is None else float(value)
    return number if number is not None and math.isfinite(number) else None


def _replay_entry(verdict, ranked):
    """One verdict's replay fields."""
    readings = {key: _number(verdict.readings[key]) for key in ranked if key in verdict.readings}
    trips = [str(trip) for trip in verdict.trips]
    return {"music": bool(verdict.music), "trips": trips, "distance": _number(verdict.distance), "readings": readings}


def parse_ear_pick(line):
    """`(choice, default, {engine: fields})` of an Ear pick line (fields empty on a pre-v1.5.1 line); None otherwise.
    A null reading is unread and left out."""
    match = EAR_PICK.search(line)
    if not match:
        return None
    record = json.loads(match.group(4)) if match.group(4) else {}
    return match.group(1), match.group(2), {name: _read_fields(fields) for name, fields in record.items()}


def _read_fields(fields):
    """One engine's parsed fields with its null (unread) readings left out."""
    readings = {key: value for key, value in fields["readings"].items() if value is not None}
    return {**fields, "readings": readings}
