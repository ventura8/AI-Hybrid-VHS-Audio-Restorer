"""The two-pass report's per-clip gate reader on real candidate-log lines."""

from pathlib import Path

from scripts import report_two_pass_confirmation as rep

SCREEN01_TASKS = Path(__file__).resolve().parents[1] / "fixtures" / "two_pass_gates" / "screen01_tasks.log"


def test_gates_by_clip_name_the_clip_and_group_of_screen01s_three_wins(tmp_path):
    """Screen 01's task, gate and group lines: each gate keeps its clip, and the wins are the three known groups."""
    (tmp_path / "cand_a").mkdir()
    (tmp_path / "cand_a" / "run.log").write_bytes(SCREEN01_TASKS.read_bytes())
    rows = rep.read_gates_by_clip(tmp_path)
    assert len(rows) == 87
    assert all(row[0] for row in rows)
    assert ("000_2015_12_17_10_56_3", 3, "incumbent", 418) in rows
    assert [row[:3] for row in rows if row[2] != "incumbent"] == [
        ("004_2015_12_17_11_3_53", 6, "cathar"),
        ("007_Interviu_Dr._Cristian_Alexandrescu_pentru_Spitalul_pentru_st", 3, "cathar"),
        ("014_Inregistrari_Sabina_22.3.1997_", 4, "auto_pure_linear"),
    ]


def test_gates_by_clip_reset_at_each_task_and_skip_unpaired_groups(tmp_path):
    """A task line drops the previous clip's unpaired gates; a group with no gate yields nothing."""
    text = (
        "[Two-pass] Group 1 (1 scene(s), 5 s): incumbent\n"
        "[G1] [Two-pass] Incumbent gate: cathar (incumbent 1.00, cathar 0.50)\n"
        "   [System] Processing Task: b.mkv\n"
        "[Two-pass] Incumbent gate: cathar (incumbent 1.00, cathar 0.50)\n"
        "[Two-pass] Group 2 (1 scene(s), 7 s): cathar\n"
    )
    (tmp_path / "cand_b").mkdir()
    (tmp_path / "cand_b" / "run.log").write_text(text, encoding="utf-8")
    assert rep.read_gates_by_clip(tmp_path) == [("b", 2, "cathar", 7)]
