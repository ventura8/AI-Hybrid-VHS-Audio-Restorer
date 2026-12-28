"""A bound guard reading the candidate lost trips the incumbent gate (`judge.missing_readings`)."""

from modules import gate_text
from modules.ear import judge

HISS = "hiss_prog_excess_db.output.median"
ROOM = "hiss_room_delta_db.output.median"
ROOM_SOURCE = "hiss_room_delta_db.source.median"
TILT = "balance_tilt_db_oct.output.median"


def _verdict(value, **extra):
    return judge.Verdict({HISS: value, **extra}, [], 3.0 * value, 1.2)


def test_the_guard_keys_are_bound_guards_outside_the_move_guards():
    assert ROOM in judge.GUARDS
    assert ROOM not in judge.MOVE_GUARDS
    assert TILT in judge.GUARDS
    assert TILT not in judge.MOVE_GUARDS


def test_a_candidate_that_lost_a_reading_the_incumbent_read_is_refused():
    held = _verdict(2.0, **{ROOM: -20.0})
    lost = _verdict(0.5)
    assert lost.passes
    assert judge.missing_readings(held, lost) == [ROOM]
    assert judge.prefer_over(held, {"cathar": lost}) == judge.INCUMBENT
    assert judge.prefer_over(held, {"cathar": _verdict(0.5, **{ROOM: -20.0})}) == "cathar"


def test_a_non_finite_reading_counts_as_lost():
    held = _verdict(2.0, **{TILT: -0.1})
    assert judge.missing_readings(held, _verdict(0.5, **{TILT: float("nan")})) == [TILT]


def test_a_reading_the_source_read_but_the_candidate_lost_trips():
    held = _verdict(2.0)
    lost = _verdict(0.5, **{ROOM_SOURCE: -10.0})
    assert judge.missing_readings(held, lost) == [ROOM]
    assert judge.prefer_over(held, {"cathar": lost}) == judge.INCUMBENT


def test_a_reading_nobody_read_stays_untripped():
    held = _verdict(2.0)
    assert not judge.missing_readings(held, _verdict(0.5))
    assert judge.prefer_over(held, {"cathar": _verdict(0.5)}) == "cathar"


def test_a_lost_reading_has_no_provisional_pass():
    held = _verdict(2.0, **{ROOM: -20.0, "hiss_pump_db.output.median": 1.0})
    lost = _verdict(0.5, **{"hiss_pump_db.output.median": 4.5})
    assert not judge.provisional_trips(held, lost)


def test_the_gate_text_names_the_missing_reading():
    held = _verdict(2.0, **{ROOM: -20.0})
    assert gate_text.gate_reason(_verdict(0.5), held) == " missing reading hiss_room_delta_db"
