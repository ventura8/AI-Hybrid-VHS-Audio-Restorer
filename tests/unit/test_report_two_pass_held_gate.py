"""A gate held for the cumulative whole-file check: read back, paired, and its choice taken from its Group line."""

from modules import gate_text
from scripts import report_two_pass_confirmation as rep

HELD = "[Two-pass] Incumbent gate: held for the cumulative check (incumbent 1.00, cathar 0.50)"


def test_gate_line_reads_a_held_gate():
    """`GATE_LINE` matches the held gate and still a plain one."""
    match = gate_text.GATE_LINE.search(HELD)
    assert match.group(1) == gate_text.HELD_GATE
    assert match.group(2) == "incumbent 1.00, cathar 0.50"
    assert gate_text.GATE_LINE.search("[Two-pass] Incumbent gate: cathar (incumbent 1.00)").group(1) == "cathar"


def test_held_gate_takes_the_kept_pick_of_its_group_line(tmp_path):
    """A held pick the cumulative check kept is named by its Group line; one it refused reads as the incumbent."""
    text = (
        "   [System] Processing Task: a.mkv\n"
        f"[G1] {HELD}\n"
        "[G2] [Two-pass] Incumbent gate: held for the cumulative check (incumbent 1.00, auto_pure_linear 0.40)\n"
        "[Two-pass] Cumulative whole-file check of G1 cathar: kept (hiss_pump_db 0.10>0.20)\n"
        "[Two-pass] Group 1 (2 scene(s), 30 s): cathar\n"
        "[Two-pass] Group 2 (1 scene(s), 12 s): incumbent\n"
    )
    (tmp_path / "cand_a").mkdir()
    (tmp_path / "cand_a" / "run.log").write_text(text, encoding="utf-8")
    assert rep.read_gates_by_clip(tmp_path) == [("a", 1, "cathar", 30), ("a", 2, "incumbent", 12)]


def test_serial_held_gate_keeps_later_groups_paired_and_its_deltas(tmp_path):
    """Unnumbered: the held gate is queued, so the next group pairs with its own gate and the deltas stay with it."""
    text = (
        f"{HELD}\n"
        "[Two-pass] Gate deltas: cathar=hiss_pump_db:0.10>0.30/0.20/-\n"
        "[Two-pass] Incumbent gate: incumbent (incumbent 1.00, cathar 2.00)\n"
        "[Two-pass] Group 1 (1 scene(s), 20 s): cathar\n"
        "[Two-pass] Group 2 (1 scene(s), 9 s): incumbent\n"
    )
    (tmp_path / "cand_a").mkdir()
    (tmp_path / "cand_a" / "run.log").write_text(text, encoding="utf-8")
    gates = rep.read_gates(tmp_path, deltas=True)
    assert [gate[:2] for gate in gates] == [("cathar", 20), ("incumbent", 9)]
    assert gates[0][3] == {"cathar": {"hiss_pump_db": (0.10, 0.30, 0.20, None)}}
    assert gates[1][3] == {}
