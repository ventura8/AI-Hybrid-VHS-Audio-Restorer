"""The two-pass preset confirmation report (`scripts/report_two_pass_confirmation.py`) on synthetic driver outputs."""

import json

from scripts import report_two_pass_confirmation as rep

LOCAL_TRIPS = """clips held by every report: 3
P      speech     trips   2 material   1 /   3  {'hiss_pump_db': 2}
P speech
  008_Interviu_SOTI                            *pump 1.0 -> 3.0; soft -20 -> -21
  012_Inregistrari                             soft -20 -> -21
"""
IA_TRIPS = """P      speech     trips   3 material   0 /  40  {}
P      music      trips   1 material   0 /  10  {}
"""
LOG = """\x1b[K    [Two-pass] Incumbent gate: apl_v10 (incumbent 2.00, auto_pure_linear 1.00 trips 1, apl_v10 0.20)
\x1b[K    [Two-pass] Group 1 (1 scene(s), 30 s): apl_v10
    [Two-pass] Incumbent gate: incumbent (incumbent 1.00, auto_pure_linear 2.00, apl_v10 unread)
    [Two-pass] Group 2 (2 scene(s), 12 s): incumbent
    [Two-pass] Group 3 (2 scene(s), 12 s): orphan
"""


def _rv2(lsd_move, noise_move):
    pair = {"S": {"lsd_db": 5.0, "residual_noise_db": -40.0}, "P": {"lsd_db": 5.0 + lsd_move, "residual_noise_db": -40.0 + noise_move}}
    return {"mid01_speech_m1": pair, "mid02_music_m3": pair, "broken": {"S": None}}


def _run(tmp_path, local_trips=LOCAL_TRIPS, rv2=(0.0, 0.0), heldout=None):
    run = tmp_path / "apl_v10"
    (run / "cand").mkdir(parents=True)
    rows = {"001_Tele7abc": {"trips": {}, "hiss": {"a": -0.5, "b": 0.3}}, "008_SOTI": {"trips": {"x": [1, 3]}, "hiss": {}}}
    (run / "local_verdict.json").write_text(json.dumps({"summary": {}, "rows": rows}), encoding="utf-8")
    (run / "local_confirm_trips.txt").write_text(local_trips, encoding="utf-8")
    (run / "ia_confirm_trips.txt").write_text(IA_TRIPS, encoding="utf-8")
    if heldout:
        (run / "heldout_confirm_trips.txt").write_text(heldout, encoding="utf-8")
    if rv2:
        (run / "rv2_reference.json").write_text(json.dumps(_rv2(*rv2)), encoding="utf-8")
    (run / "cand" / "run.log").write_text(LOG, encoding="utf-8")
    return run


def test_trip_reports_are_summed_and_material_clips_named(tmp_path):
    run = _run(tmp_path)
    local = rep.read_trips(run / "local_confirm_trips.txt")
    assert local == {"clips": 3, "strict": 2, "material": 1, "material_clips": ["008_Interviu_SOTI"]}
    assert rep.read_trips(run / "ia_confirm_trips.txt")["strict"] == 4
    assert rep.read_trips(run / "nope.txt") is None
    assert rep.tata_material(local) == ["008_Interviu_SOTI"] and rep.tata_material(None) == []


def test_gates_count_wins_seconds_and_blocked_losers(tmp_path):
    gates = rep.read_gates(_run(tmp_path))
    assert gates[0] == ("apl_v10", 30, {"incumbent": [], "auto_pure_linear": ["1 trips"], "apl_v10": []})
    wins = rep.preset_wins(gates)
    assert {k: v for k, v in wins["apl_v10"].items() if k != "guards"} == {"groups": 1, "seconds": 30, "lost": 1, "blocked": 0}
    assert wins["auto_pure_linear"]["lost"] == 2 and wins["auto_pure_linear"]["blocked"] == 1
    assert dict(wins["auto_pure_linear"]["guards"]) == {"1 trips": 1}


def test_v151_gate_reasons_name_the_blocking_guards():
    line = (
        "    [Two-pass] Incumbent gate: incumbent (incumbent 1.00, auto_pure_linear 2.00 trips hiss_pump_db,hiss_prog_kept_hf_db, "
        "apl_v10 0.50 moved hiss_pump_db, cathar_bias4 0.90 tie, cathar 3.00)\n    [Two-pass] Group 1 (1 scene(s), 20 s): incumbent\n"
    )
    entries = rep._gates_in(line)[0][2]
    assert entries["auto_pure_linear"] == ["hiss_pump_db", "hiss_prog_kept_hf_db"]
    assert entries["apl_v10"] == ["hiss_pump_db (moved)"] and entries["cathar_bias4"] == ["tie"] and entries["cathar"] == []
    rows = rep.preset_lines(rep._gates_in(line))
    assert "| auto_pure_linear | 0 | 0 | 1 | 1 | hiss_pump_db 1, hiss_prog_kept_hf_db 1 |" in rows
    assert "| cathar | 0 | 0 | 1 | 0 | - |" in rows


def test_v150_trip_counts_still_read():
    line = "[Two-pass] Incumbent gate: incumbent (incumbent 1.00, cathar 2.00 trips 3, auto_pure_linear 1.50 trips 0)\n"
    line += "[Two-pass] Group 1 (1 scene(s), 9 s): incumbent\n"
    assert rep._gates_in(line)[0][2] == {"incumbent": [], "cathar": ["3 trips"], "auto_pure_linear": []}


def test_hiss_and_rv2_readings(tmp_path):
    run = _run(tmp_path, rv2=(0.2, -1.0))
    assert rep.hiss_counts(rep.read_local(run / "local_verdict.json")["rows"]) == (1, 1)
    assert rep.read_local(tmp_path / "missing.json") is None
    fixtures, lsd, noise = rep.read_rv2(run / "rv2_reference.json")
    assert fixtures == 2 and round(lsd, 2) == 0.2 and round(noise, 2) == -1.0


def test_missing_or_empty_rv2_reads_none(tmp_path):
    assert rep.read_rv2(tmp_path / "missing.json") is None
    (tmp_path / "empty.json").write_text("{}", encoding="utf-8")
    assert rep.read_rv2(tmp_path / "empty.json") is None


def test_a_material_trip_on_a_tata_tape_and_rv2_drift_refuse(tmp_path):
    text = rep.run_section(_run(tmp_path, rv2=(0.2, 0.0)))
    verdict = text[-2]
    assert verdict.startswith("Verdict: does not ship") and "Tata" in verdict and "realistic-v2 further" in verdict
    assert "| local | 3 | 2 | 1 | 1 / 1 |" in text and "| IA | 50 | 4 | 0 | n/a |" in text
    assert "| apl_v10 | 1 | 30 | 1 | 0 | - |" in text


def test_a_clean_run_ships(tmp_path):
    clean = LOCAL_TRIPS.replace("material   1", "material   0").replace("*pump", "pump")
    run = _run(tmp_path, local_trips=clean, heldout="P      speech     trips   0 material   0 /   5  {}\n")
    text = rep.report([run])
    assert "Verdict: ships." in text and "| held-out | 5 | 0 | 0 | n/a |" in text


def test_missing_steps_and_material_ia_trips_never_ship(tmp_path):
    run = _run(tmp_path, rv2=None, heldout="P      speech     trips   2 material   2 /   5  {}\n")
    ships, reasons = rep.verdict(
        rep.read_trips(run / "local_confirm_trips.txt"), None, None, rep.read_trips(run / "heldout_confirm_trips.txt")
    )
    assert not ships and "no IA step" in reasons and "no realistic-v2 step" in reasons and "2 material held-out trips" in reasons
    assert "Realistic-v2: not run." in rep.run_section(run)


def test_main_prints_or_writes(tmp_path, capsys):
    run = _run(tmp_path)
    out = tmp_path / "r.md"
    assert rep.main([str(run), "--out", str(out)]).startswith("## Two-pass preset confirmation")
    assert out.read_text(encoding="utf-8").startswith("## Two-pass")
    rep.main([str(run)])
    assert "### Presets `apl_v10`" in capsys.readouterr().out
