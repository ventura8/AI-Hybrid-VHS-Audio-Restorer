"""Log text of the two-pass incumbent gates (`two_pass.gate`, `two_pass_cluster.judge_cluster`).

A verdict reads as its name and distance; a candidate that lost the gate also names why: the defect kinds it damages,
the own-context guards that refused it, the bound guards it trips, the move guards it moves worse than the incumbent,
or `tie` when it reads lower inside the tie band.
The patterns that read those lines back (`scripts/report_two_pass_confirmation.py`) sit here beside the formatter, so
the two cannot drift: `GATE_LINE` is one incumbent gate's log line (a held gate's choice reads `HELD_GATE`),
`GATE_ENTRY` one candidate's text in it (a v1.5.0
log's `trips <n>` count included). `EAR_PICK` is the auto engine pick's line; since v1.5.1 it ends in
` replay {json}` (`pick_replay_text`), each engine's music flag, trip names, distance and ranked readings, which
`parse_ear_pick` reads back so `judge.prefer` can re-run the pick.
"""

import json
import math
import re

# A long group the cumulative whole-file check defers logs `held for the cumulative check` in place of its choice; the
# check's pick (`two_pass_whole_gate.resolve`) is known only from the group's later `Group n (...): <engine>` line.
HELD_GATE = "held for the cumulative check"
OWN_CONTEXT_REFUSED = "refused own-context"
GATE_LINE = re.compile(r"\[Two-pass\] Incumbent gate: (" + HELD_GATE + r"|\S+) \((.*)\)")
EAR_PICK = re.compile(r"\[Two-pass\] Ear pick: (\S+) \(rule ([^\s;]+); ")
_REPLAY = ") replay "
GATE_ENTRY = re.compile(
    rf"(\S+) (unread|-?[\d.]+)(?: (trips|moved|damages|missing reading|unread on incumbent|{OWN_CONTEXT_REFUSED}) (\S+)| (tie))?$"
)


def verdict_text(name, verdict):
    """`name`, its distance (or `unread`) and how many bound guards it trips."""
    distance = "unread" if verdict.distance is None else f"{verdict.distance:.2f}"
    return f"{name} {distance}" + (f" trips {len(verdict.trips)}" if verdict.trips else "")


def reading_names(keys):
    """The reading names of `keys` (`hiss_pump_db.output.median` -> `hiss_pump_db`), comma-joined."""
    return ",".join(key.split(".", 1)[0] for key in keys)


def gate_text(name, verdict, held, choice, damaged=None, own_refused=None):
    """A gate candidate's distance and why it lost to the incumbent `held`: the defect kinds it damages (`damaged`,
    `modules/ear/defect_damage.py`), the own-context guards that refused it (`own_refused`), else its guards. Nothing
    for the pick or an unread render."""
    distance = "unread" if verdict.distance is None else f"{verdict.distance:.2f}"
    return f"{name} {distance}" + ("" if name == choice else _lost_text(verdict, held, damaged, own_refused))


def _lost_text(verdict, held, damaged, own_refused=None):
    if damaged:
        return f" damages {','.join(damaged)}"
    if own_refused:
        return f" {OWN_CONTEXT_REFUSED} {reading_names(own_refused)}"
    return "" if verdict.distance is None else gate_reason(verdict, held)


def gate_reason(verdict, held):
    """The reason text of a read candidate that lost the gate to `held` (empty when it simply read higher)."""
    from .ear import judge

    refusal = _refusal(verdict, held, judge)
    if refusal:
        return refusal
    return " tie" if held.distance is not None and verdict.distance < held.distance else ""


def _refusal(verdict, held, judge):
    """The first of: the guards tripped, the bound guard readings lost, the hiss the incumbent
    did not read, the move guards moved worse (empty: none)."""
    for label, keys in (
        ("trips", judge.bound_trips(held, verdict)),
        (judge.MISSING_READING, judge.missing_readings(held, verdict)),
        (judge.UNREAD_TRIP, judge.unread_trips(held, verdict)),
        ("moved", judge.moved_worse(held, verdict)),
    ):
        if keys:
            return f" {label} {reading_names(keys)}"
    return ""


# One line after an incumbent gate's: per read candidate, each guard it reads worse than the incumbent (or lost), as
# `reading:incumbent>candidate/max_move/bound` (`-` for no max_move, no bound or an unread value), candidates split by
# "; ". Log text only: the gate's decision is made before it is written.
GATE_DELTAS = re.compile(r"\[Two-pass\] Gate deltas: (.*)$")
DELTA_ENTRY = re.compile(r"([^:,]+):([^\s>]+)>([^\s/]+)/([^\s/]+)/(\S+)$")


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

    rules = dict(judge.move_guards())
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
        found[name] = {key: value for key, value in map(_parsed, filter(DELTA_ENTRY.match, body.split(",")))}
    return found


def _parsed(entry):
    match = DELTA_ENTRY.match(entry)
    return match.group(1), tuple(None if value == "-" else float(value) for value in match.groups()[1:])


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
    _, _, replay = line[slice(match.end(), None)].rstrip().partition(_REPLAY)
    record = json.loads(replay) if replay else {}
    return match.group(1), match.group(2), {name: _read_fields(fields) for name, fields in record.items()}


def _read_fields(fields):
    """One engine's parsed fields with its null (unread) readings left out."""
    readings = {key: value for key, value in fields["readings"].items() if value is not None}
    return {**fields, "readings": readings}
