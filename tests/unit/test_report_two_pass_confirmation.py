"""The two-pass preset confirmation report (`scripts/report_two_pass_confirmation.py`) on synthetic driver outputs."""

import json
from pathlib import Path

import pytest

from scripts import report_two_pass_confirmation as rep
from scripts.confirm_presets_tally import STEP_COMPLETE

LOCAL_TRIPS = """clips held by every report: 3
P      speech     trips   2 material   1 /   3  {'hiss_pump_db': 2}
P speech
  008_ht08                            *pump 1.0 -> 3.0; soft -20 -> -21
  012_ht12                             soft -20 -> -21
# step complete
"""
IA_TRIPS = """P      speech     trips   3 material   0 /  40  {}
P      music      trips   1 material   0 /  10  {}
# step complete
"""
LOG = """\x1b[K    [Two-pass] Incumbent gate: apl_v10 (incumbent 2.00, auto_pure_linear 1.00 trips 1, apl_v10 0.20)
\x1b[K    [Two-pass] Group 1 (1 scene(s), 30 s): apl_v10
    [Two-pass] Incumbent gate: incumbent (incumbent 1.00, auto_pure_linear 2.00, apl_v10 unread)
    [Two-pass] Group 2 (2 scene(s), 12 s): incumbent
    [Two-pass] Group 3 (2 scene(s), 12 s): orphan
"""


def _rv2(lsd_move, noise_move):
    alignment = {"alignment": {"status": "ok"}}
    pair = {
        "S": {"lsd_db": 5.0, "residual_noise_db": -40.0, **alignment},
        "P": {"lsd_db": 5.0 + lsd_move, "residual_noise_db": -40.0 + noise_move, **alignment},
    }
    return {"mid01_speech_m1": pair, "mid02_music_m3": pair, "broken": {"S": None}}


GOLD_ROWS = {"001_ht01": {}, "008_ht08": {"x": [1, 3]}, "010_ht10": {}, "017_ht17": {}}


def _complete(data):
    return json.dumps({**data, "complete": STEP_COMPLETE})


def _full_count(names, scored=None):
    clips = [f"{name.replace('_', '')}.mkv" for name in names]
    evidence = {"manifest": clips, "rendered": clips, "skipped": []}
    return _complete({"expected": len(clips), "scored": len(clips) if scored is None else scored, "coverage": evidence})


def _run(tmp_path, local_trips=LOCAL_TRIPS, rv2=(0.0, 0.0), heldout=None, hiss=(-0.5, 0.3)):
    run = tmp_path / "apl_v10"
    (run / "cand").mkdir(parents=True)
    rows = {name: {"trips": trips, "hiss": {}} for name, trips in GOLD_ROWS.items()}
    rows["001_ht01"]["hiss"] = dict(zip("ab", hiss))
    summary = {"scored": 4, "of": 4, "tripped": 1, "hiss_worse": 0, "unread": 0}
    (run / "local_verdict.json").write_text(_complete({"summary": summary, "rows": rows}), encoding="utf-8")
    (run / "local_confirm_trips.txt").write_text(local_trips, encoding="utf-8")
    (run / "ia_confirm_trips.txt").write_text(IA_TRIPS, encoding="utf-8")
    (run / "ia_summary.json").write_text(_full_count([f"ia{i}" for i in range(50)]), encoding="utf-8")
    if heldout:
        (run / "heldout_confirm_trips.txt").write_text(heldout + STEP_COMPLETE + "\n", encoding="utf-8")
        (run / "heldout_summary.json").write_text(_complete({"expected": 5, "scored": 5}), encoding="utf-8")
    if rv2:
        (run / "rv2_reference.json").write_text(json.dumps(_rv2(*rv2)), encoding="utf-8")
        (run / "rv2_summary.json").write_text(_full_count(["mid01_speech_m1", "mid02_music_m3"]), encoding="utf-8")
    (run / "cand" / "run.log").write_text(LOG, encoding="utf-8")
    return run


def test_trip_reports_are_summed_and_material_clips_named(tmp_path):
    run = _run(tmp_path)
    local = rep.read_trips(run / "local_confirm_trips.txt")
    assert (local, rep.read_trips(run / "ia_confirm_trips.txt")["strict"]) == (
        {"clips": 3, "strict": 2, "material": 1, "material_clips": ["008_ht08"]},
        4,
    )
    assert rep.read_trips(run / "nope.txt") is None
    assert rep.gold_material(local) == ["008_ht08"]
    assert rep.gold_material(None) == []


def test_gates_count_wins_seconds_and_blocked_losers(tmp_path):
    gates = rep.read_gates(_run(tmp_path))
    assert gates[0] == ("apl_v10", 30, {"incumbent": [], "auto_pure_linear": ["1 trips"], "apl_v10": []})
    wins = rep.preset_wins(gates)
    assert ({k: v for k, v in wins["apl_v10"].items() if k != "guards"}, wins["auto_pure_linear"]["lost"]) == (
        {"groups": 1, "seconds": 30, "lost": 1, "blocked": 0},
        2,
    )
    assert wins["auto_pure_linear"]["blocked"] == 1
    assert dict(wins["auto_pure_linear"]["guards"]) == {"1 trips": 1}


def test_v151_gate_reasons_name_the_blocking_guards():
    line = (
        "    [Two-pass] Incumbent gate: incumbent (incumbent 1.00, auto_pure_linear 2.00 trips hiss_pump_db,hiss_prog_kept_hf_db, "
        "apl_v10 0.50 moved hiss_pump_db, cathar_bias4 0.90 tie, cathar 3.00)\n    [Two-pass] Group 1 (1 scene(s), 20 s): incumbent\n"
    )
    entries = rep._gates_in(line)[0][2]
    assert (entries["auto_pure_linear"], entries["apl_v10"], entries["cathar_bias4"]) == (
        ["hiss_pump_db", "hiss_prog_kept_hf_db"],
        ["hiss_pump_db (moved)"],
        ["tie"],
    )
    assert entries["cathar"] == []
    rows = rep.preset_lines(rep._gates_in(line))
    assert "| auto_pure_linear | 0 | 0 | 1 | 1 | hiss_pump_db 1, hiss_prog_kept_hf_db 1 |" in rows
    assert "| cathar | 0 | 0 | 1 | 0 | - |" in rows


def test_own_context_refusal_parses_beside_old_gate_reasons():
    line = (
        "    [Two-pass] Incumbent gate: incumbent (incumbent 211.58, "
        "region_planned_hiss 207.31 refused own-context hiss_prog_kept_soft_db,hiss_pump_db, "
        "region_planned_hiss_light 208.87 tie, region_planned_cathar 220.00 damages click:0/0.00>1/5.00)\n"
        "    [Two-pass] Group 1 (1 scene(s), 20 s): incumbent\n"
    )
    entries = rep._gates_in(line)[0][2]
    assert entries["region_planned_hiss"] == ["hiss_prog_kept_soft_db (own-context)", "hiss_pump_db (own-context)"]
    assert entries["region_planned_hiss_light"] == ["tie"]
    assert entries["region_planned_cathar"] == ["click:0/0.00>1/5.00"]


SCREEN01 = Path(__file__).resolve().parents[1] / "fixtures" / "two_pass_gates" / "screen01_gates.log"


def test_numbered_gates_pair_with_their_own_group():
    """v1.5.1 logs every `[Gk]` gate before all the `Group k` lines; the last gate must not take Group 1's slot."""
    text = (
        "[G1] [Two-pass] Incumbent gate: incumbent (incumbent 1.00, cathar 2.00)\n"
        "[G2 retry] [Two-pass] Incumbent gate: cathar (incumbent 0.90 trips 1, cathar 0.00)\n"
        "[Two-pass] Group 1 (1 scene(s), 16 s): incumbent\n"
        "[Two-pass] Group 2 (1 scene(s), 18 s): cathar\n"
        "[Two-pass] Group 3 (1 scene(s), 9 s): incumbent\n"
    )
    assert [gate[:2] for gate in rep._gates_in(text)] == [("incumbent", 16), ("cathar", 18)]


def test_screen01_log_reads_every_gate_and_its_three_wins():
    """Screen 01's gate and group lines (`two_pass_defect_repair`): 87 gates, wins on 118 s, 502 s and 30 s."""
    gates = rep._gates_in(SCREEN01.read_text(encoding="utf-8"))
    assert len(gates) == 87
    assert [gate[:2] for gate in gates if gate[0] != "incumbent"] == [("cathar", 118), ("cathar", 502), ("auto_pure_linear", 30)]
    wins = rep.preset_wins(gates)
    assert (wins["cathar"]["groups"], wins["cathar"]["seconds"]) == (2, 620)
    assert (wins["auto_pure_linear"]["groups"], wins["auto_pure_linear"]["seconds"]) == (1, 30)


def test_v150_trip_counts_still_read():
    line = "[Two-pass] Incumbent gate: incumbent (incumbent 1.00, cathar 2.00 trips 3, auto_pure_linear 1.50 trips 0)\n"
    line += "[Two-pass] Group 1 (1 scene(s), 9 s): incumbent\n"
    assert rep._gates_in(line)[0][2] == {"incumbent": [], "cathar": ["3 trips"], "auto_pure_linear": []}


def test_hiss_and_rv2_readings(tmp_path):
    run = _run(tmp_path, rv2=(0.2, -1.0))
    assert rep.hiss_counts(rep.read_local(run / "local_verdict.json")["rows"]) == (1, 1)
    assert rep.read_local(tmp_path / "missing.json") is None
    fixtures, lsd, noise = rep.read_rv2(run / "rv2_reference.json")
    assert (fixtures, lsd) == (2, pytest.approx(0.2, abs=0.005))
    assert noise == pytest.approx(-1.0, abs=0.005)


def test_missing_or_empty_rv2_reads_none(tmp_path):
    assert rep.read_rv2(tmp_path / "missing.json") is None
    (tmp_path / "empty.json").write_text("{}", encoding="utf-8")
    assert rep.read_rv2(tmp_path / "empty.json") is None


def test_a_material_trip_on_a_gold_tape_and_rv2_drift_refuse(tmp_path):
    text = rep.run_section(_run(tmp_path, rv2=(0.2, 0.0)))
    verdict = text[-2]
    assert (bool(verdict.startswith("Verdict: does not ship")), ("Gold" in verdict), ("realistic-v2 further" in verdict)) == (
        True,
        True,
        True,
    )
    assert "| local | 3 | 2 | 1 | 1 / 1 |" in text
    assert "| IA | 50 | 4 | 0 | n/a |" in text
    assert "| apl_v10 | 1 | 30 | 1 | 0 | - |" in text


def test_a_clean_run_ships(tmp_path):
    run = _clean_run(tmp_path, heldout=True)
    text = rep.report([run])
    assert "Verdict: ships." in text
    assert "| held-out | 5 | 0 | 0 | n/a |" in text


def _ships(run):
    return rep.run_section(run)[-2]


def _clean_run(tmp_path, heldout=False):
    clean = "P speech trips 0 material 0 / 4 {}\n# step complete\n"
    run = _run(tmp_path, local_trips=clean, heldout="P speech trips 0 material 0 / 5 {}\n" if heldout else None, hiss=(-0.5, -0.3))
    (run / "ia_confirm_trips.txt").write_text(clean.replace("/ 4", "/ 50"), encoding="utf-8")
    rows = {name: {"trips": {}, "hiss": {}} for name in GOLD_ROWS}
    rows["001_ht01"]["hiss"] = {"x": -0.5}
    rows["001_ht01"]["better"] = {"distance": [1.0, 0.5], "margin": 0.5}
    reference = _rv2(0, 0)
    reference.pop("broken")
    (run / "rv2_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    local = {"summary": {"of": 4, "scored": 4, "tripped": 0}, "rows": rows, "manifest": list(rows)}
    (run / "local_verdict.json").write_text(_complete(local), encoding="utf-8")
    if heldout:
        held_rows = {f"h{i}": {"trips": {}, "hiss": {}} for i in range(5)}
        inputs = {"manifest": list(held_rows), "score_tag": "current"}
        (run / "heldout_inputs.json").write_text(_complete(inputs), encoding="utf-8")
        count = {"expected": 5, "scored": 5, "coverage": inputs}
        (run / "heldout_summary.json").write_text(_complete(count), encoding="utf-8")
        held = {"summary": {"of": 5, "scored": 5}, "rows": held_rows, **inputs}
        (run / "heldout_verdict.json").write_text(_complete(held), encoding="utf-8")
    return run


def _joined(run, lsd_move, scored=2):
    pair = _rv2(lsd_move, 0.0)["mid01_speech_m1"]
    (run / "rv2joined_reference.json").write_text(json.dumps({"join00_hiss": pair, "join01_hum": pair}), encoding="utf-8")
    (run / "rv2joined_summary.json").write_text(_full_count(["join00_hiss", "join01_hum"], scored), encoding="utf-8")
