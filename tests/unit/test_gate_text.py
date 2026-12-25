"""The two-pass gates' log text: a losing candidate names its reason (modules/gate_text.py)."""

import pytest

from modules import gate_text


def test_verdict_text_names_an_unread_verdict_and_its_trips():
    from modules.ear import judge

    assert "unread" in gate_text.verdict_text("x", judge.Verdict())
    assert "trips 1" in gate_text.verdict_text("x", judge.Verdict({}, ["g"], 1.0))


_PUMP, _SOFT = "hiss_pump_db.output.median", "hiss_prog_kept_soft_db.output.median"


@pytest.mark.parametrize(
    ("readings", "trips", "distance", "choice", "expected"),
    [
        ({}, [_PUMP, "g.output.tail"], 1.0, "incumbent", "c 1.00 trips hiss_pump_db,g"),
        ({_PUMP: 9.0, _SOFT: -20.0}, [], 2.0, "incumbent", "c 2.00 moved hiss_pump_db,hiss_prog_kept_soft_db"),
        ({_PUMP: 1.0, _SOFT: -10.0}, [], 4.5, "incumbent", "c 4.50 tie"),
        ({_PUMP: 1.0, _SOFT: -10.0}, [], 6.0, "incumbent", "c 6.00"),
        ({_PUMP: 1.0, _SOFT: -10.0}, [], 4.5, "c", "c 4.50"),
        ({}, [], None, "incumbent", "c unread"),
    ],
)
def test_gate_text_names_why_a_candidate_lost(readings, trips, distance, choice, expected):
    from modules.ear import judge

    held = judge.Verdict({_PUMP: 1.0, _SOFT: -10.0}, [], 5.0, 1.0)
    assert gate_text.gate_text("c", judge.Verdict(readings, trips, distance, 1.0), held, choice) == expected


@pytest.mark.parametrize(
    ("readings", "trips", "distance", "kind", "names"),
    [
        ({}, [_PUMP], 1.0, "trips", "hiss_pump_db"),
        ({_PUMP: 9.0, _SOFT: -20.0}, [], 2.0, "moved", "hiss_pump_db,hiss_prog_kept_soft_db"),
    ],
)
def test_the_log_patterns_read_back_what_the_gate_writes(readings, trips, distance, kind, names):
    from modules.ear import judge

    held = judge.Verdict({_PUMP: 1.0, _SOFT: -10.0}, [], 5.0, 1.0)
    text = gate_text.gate_text("c", judge.Verdict(readings, trips, distance, 1.0), held, "incumbent")
    line = f"    [Two-pass] Incumbent gate: incumbent ({gate_text.verdict_text('incumbent', held)}, {text})"
    entry = gate_text.GATE_ENTRY.match(gate_text.GATE_LINE.search(line).group(2).split(", ")[1])
    assert (entry.group(1), entry.group(3), entry.group(4)) == ("c", kind, names)


def test_deltas_text_lists_only_the_guards_a_read_candidate_moves_worse():
    from modules.ear import judge

    held = judge.Verdict({_PUMP: 1.0, _SOFT: -10.0, "balance_top_db.output.median": -0.5}, [], 2.0)
    verdicts = {
        "cathar": judge.Verdict({_PUMP: 4.5, _SOFT: -9.0, "hiss_room_delta_db.output.median": -60.0}, [], 1.0),
        "apl": judge.Verdict({_PUMP: 0.5, _SOFT: -9.0, "balance_top_db.output.median": -0.5}, [], 1.0),
        "unread": judge.Verdict({_PUMP: 20.0}),
    }
    text = gate_text.deltas_text(verdicts, held)
    assert text == "cathar=hiss_pump_db:1.00>4.50/3.00/12.00,balance_top_db:-0.50>-/0.25/-1.00,hiss_room_delta_db:->-60.00/-/-54.00"
    assert gate_text.read_deltas(text) == {
        "cathar": {
            "hiss_pump_db": (1.0, 4.5, 3.0, 12.0),
            "balance_top_db": (-0.5, None, 0.25, -1.0),
            "hiss_room_delta_db": (None, -60.0, None, -54.0),
        }
    }
    assert gate_text.deltas_text({"apl": verdicts["apl"]}, held) == ""


def test_read_deltas_skips_empty_parts_and_malformed_entries():
    assert gate_text.read_deltas("a=x:1.00>2.00/-/-,junk; ; b=") == {"a": {"x": (1.0, 2.0, None, None)}, "b": {}}


def test_gate_text_logs_own_context_refusal_with_guards_and_parses_back():
    from modules.ear import judge

    held = judge.Verdict({_PUMP: 1.0}, [], 5.0, 1.0)
    candidate = judge.Verdict({_PUMP: 1.0}, [], 2.0, 1.0)
    text = gate_text.gate_text("c", candidate, held, "incumbent", own_refused=[_PUMP, _SOFT])
    assert text == "c 2.00 refused own-context hiss_pump_db,hiss_prog_kept_soft_db"
    line = f"    [Two-pass] Incumbent gate: incumbent ({gate_text.verdict_text('incumbent', held)}, {text})"
    entry = gate_text.GATE_ENTRY.match(gate_text.GATE_LINE.search(line).group(2).split(", ")[1])
    assert (entry.group(1), entry.group(3), entry.group(4)) == ("c", gate_text.OWN_CONTEXT_REFUSED, "hiss_pump_db,hiss_prog_kept_soft_db")
