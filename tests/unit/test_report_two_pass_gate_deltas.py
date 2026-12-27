"""The `Gate deltas:` lines of the two-pass incumbent gate, read back by `scripts/report_two_pass_confirmation.py`."""

from scripts import report_two_pass_confirmation as rep
from tests.unit.test_report_two_pass_confirmation import SCREEN01

DELTAS_LOG = (
    "[G1] [Two-pass] Incumbent gate: incumbent (incumbent 1.00, cathar 2.00 moved hiss_pump_db)\n"
    "[G1] [Two-pass] Gate deltas: cathar=hiss_pump_db:1.00>9.00/3.00/12.00\n"
    "[G2] [Two-pass] Incumbent gate: cathar (incumbent 0.90, cathar 0.00)\n"
    "[Two-pass] Group 1 (1 scene(s), 16 s): incumbent\n"
    "[Two-pass] Group 2 (1 scene(s), 18 s): cathar\n"
)
PUMP_DELTA = {"cathar": {"hiss_pump_db": (1.0, 9.0, 3.0, 12.0)}}


def test_gate_deltas_attach_to_the_gate_logged_before_them():
    gates = rep._gates_in(DELTAS_LOG, deltas=True)
    assert gates[0] == ("incumbent", 16, {"incumbent": [], "cathar": ["hiss_pump_db (moved)"]}, PUMP_DELTA)
    assert gates[1][3] == {}
    assert rep._gates_in(DELTAS_LOG) == [gate[:3] for gate in gates]


def test_read_gates_with_deltas_and_by_clip_on_a_deltas_log(tmp_path):
    (tmp_path / "cand1").mkdir()
    (tmp_path / "cand1" / "run.log").write_text("[System] Processing Task: clip.mkv\n" + DELTAS_LOG, encoding="utf-8")
    assert [gate[3] for gate in rep.read_gates(tmp_path, deltas=True)] == [PUMP_DELTA, {}]
    assert rep.read_gates_by_clip(tmp_path) == [("clip", 1, "incumbent", 16), ("clip", 2, "cathar", 18)]


def test_old_logs_read_the_same_with_deltas_requested():
    """The real screen 01 log predates the deltas line: the gates and pairing are unchanged, each with no deltas."""
    text = SCREEN01.read_text(encoding="utf-8")
    plain, with_deltas = rep._gates_in(text), rep._gates_in(text, deltas=True)
    assert [gate[:3] for gate in with_deltas] == plain
    assert all(gate[3] == {} for gate in with_deltas)


def test_a_deltas_line_before_any_gate_is_ignored():
    text = "[Two-pass] Gate deltas: cathar=x:1.00>2.00/-/-\n[Two-pass] Group 1 (1 scene(s), 3 s): incumbent\n"
    assert rep._gates_in(text) == []
