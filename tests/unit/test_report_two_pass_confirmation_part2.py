"""Second half of the tests of ``test_report_two_pass_confirmation`` (split to keep each file's maintainability index at or above 20)."""

import json

import pytest

from scripts import report_two_pass_confirmation as rep
from tests.unit.test_report_two_pass_confirmation import LOCAL_TRIPS, _clean_run, _complete, _joined, _run, _ships


def test_missing_steps_and_material_ia_trips_never_ship(tmp_path):
    run = _run(tmp_path, rv2=None, heldout="P      speech     trips   2 material   2 /   5  {}\n")
    ships, reasons = rep.verdict(
        rep.read_trips(run / "local_confirm_trips.txt"), None, None, rep.read_trips(run / "heldout_confirm_trips.txt")
    )
    assert (bool(ships), ("no IA step" in reasons)) == (False, True)
    assert "no realistic-v2 step" in reasons
    assert "2 material held-out trips" in reasons
    assert "Realistic-v2: not run." in rep.run_section(run)


def test_main_prints_or_writes(tmp_path, capsys):
    run = _run(tmp_path)
    out = tmp_path / "r.md"
    assert rep.main([str(run), "--out", str(out)]).startswith("## Two-pass preset confirmation")
    assert out.read_text(encoding="utf-8").startswith("## Two-pass")
    rep.main([str(run)])
    assert "### Presets `apl_v10`" in capsys.readouterr().out


def test_an_unfinished_trips_file_is_missing_not_zero(tmp_path):
    run = _run(tmp_path)
    (run / "ia_confirm_trips.txt").write_text("P      speech     trips   0 material   0 /  40  {}\n", encoding="utf-8")
    assert rep.read_trips(run / "ia_confirm_trips.txt") is None
    assert "no IA step" in _ships(run)


def test_a_set_scored_short_or_without_its_count_never_ships(tmp_path):
    clean = LOCAL_TRIPS.replace("material   1", "material   0").replace("*pump", "pump")
    run = _run(tmp_path, local_trips=clean, hiss=(-0.5, -0.3))
    (run / "ia_summary.json").write_text(_complete({"expected": 50, "scored": 49}), encoding="utf-8")
    (run / "rv2_summary.json").unlink()
    verdict = _ships(run)
    assert "ia scored 49 of 50" in verdict
    assert "no rv2 count" in verdict


def test_a_missing_gold_tape_or_a_short_local_run_never_ships(tmp_path):
    run = _run(tmp_path)
    local = json.loads((run / "local_verdict.json").read_text(encoding="utf-8"))
    del local["rows"]["010_ht10"]
    local["summary"]["scored"] = 3
    del local["complete"]
    (run / "local_verdict.json").write_text(json.dumps(local), encoding="utf-8")
    assert "no local verdict" in _ships(run)
    (run / "local_verdict.json").write_text(_complete(local), encoding="utf-8")
    verdict = _ships(run)
    assert "Gold tape 010_* not scored" in verdict
    assert "local scored 3 of 4" in verdict


def test_material_trips_on_any_local_tape_and_worse_hiss_block(tmp_path):
    other = LOCAL_TRIPS.replace("*pump", "pump").replace("soft -20 -> -21\n# step", "*soft -20 -> -21\n# step")
    verdict = _ships(_run(tmp_path, local_trips=other))
    assert "material trips on other local tapes: 012_ht12" in verdict
    assert "1 local hiss readings worse" in verdict


def test_unread_guards_are_reported_not_blocking(tmp_path):
    run = _clean_run(tmp_path)
    local = json.loads((run / "local_verdict.json").read_text(encoding="utf-8"))
    local["rows"]["001_ht01"]["unread"] = ["dsp.x.output.median"]
    (run / "local_verdict.json").write_text(_complete(local), encoding="utf-8")
    text = rep.run_section(run)
    assert "Guards neither side reads: 001_ht01 (dsp.x.output.median)." in text
    assert text[-2] == "Verdict: ships."
    assert rep.verdict(None, None, None) == (False, ["no local step", "no IA step", "no realistic-v2 step", "no set counts"])


def test_the_joined_set_reports_its_line_and_ships_when_it_holds(tmp_path):
    run = _clean_run(tmp_path)
    _joined(run, 0.0)
    text = rep.run_section(run)
    assert "Realistic-v2 joined: 2 multi-scene fixtures, median LSD move +0.00 dB, residual noise +0.00 dB." in text
    assert text[-2] == "Verdict: ships."


def test_the_joined_set_drifting_or_scored_short_blocks(tmp_path):
    run = _clean_run(tmp_path)
    _joined(run, 0.3, scored=1)
    verdict = _ships(run)
    assert "realistic-v2 joined further from its targets (LSD +0.30" in verdict
    assert "rv2joined scored 1 of 2" in verdict
    (run / "rv2joined_summary.json").unlink()
    assert "no rv2joined count" in _ships(run)


def test_a_run_without_the_joined_set_has_no_joined_line(tmp_path):
    text = rep.run_section(_clean_run(tmp_path))
    assert not [line for line in text if line.startswith("Realistic-v2 joined")]


def test_empty_reference_cannot_ship_with_an_unkeyed_proof(tmp_path):
    run = _clean_run(tmp_path)
    path = run / "rv2_reference.json"
    path.write_text("{}", encoding="utf-8")
    scope = {"manifest": ["one.mkv"], "rendered": [], "skipped": ["one.mkv"], "key": {"rev": "current"}}
    (run / "rv2_summary.json").write_text(_complete({"expected": 0, "scored": 0, "coverage": scope}), encoding="utf-8")
    proof = run / "rv2_skip_proof.json"
    record = {"identical": True, "clip": "one.mkv"}
    proof.write_text(json.dumps({**record, "key": scope["key"]}), encoding="utf-8")
    assert _ships(run) == "Verdict: ships."
    proof.write_text(json.dumps(record), encoding="utf-8")
    assert rep.read_rv2(path) is None
    assert "does not ship" in _ships(run)


@pytest.mark.parametrize("file", ["inputs", "verdict", "summary"])
def test_stale_heldout_score_identity_never_ships(tmp_path, file):
    run = _clean_run(tmp_path, heldout=True)
    assert _ships(run) == "Verdict: ships."
    path = run / f"heldout_{file}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.get("coverage", data)["score_tag"] = "stale"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert "does not ship" in _ships(run)


@pytest.mark.parametrize("change", ["different", "legacy", "interrupted"])
def test_current_heldout_inputs_must_match_the_verdict(tmp_path, change):
    run = _clean_run(tmp_path, heldout=True)
    path = run / "heldout_inputs.json"
    inputs = json.loads(path.read_text(encoding="utf-8"))
    inputs["manifest"] = [f"new{i}" for i in range(5)]
    text = {"different": json.dumps(inputs), "legacy": json.dumps(inputs["manifest"]), "interrupted": "{"}
    path.write_text(text[change], encoding="utf-8")
    assert "does not ship" in _ships(run)


def test_strict_guard_only_blocks_a_clean_material_tally(tmp_path):
    run = _clean_run(tmp_path)
    path = run / "local_verdict.json"
    data = rep.read_local(path)
    data["rows"]["008_ht08"]["trips"] = {"hiss_island_kurt": [0.0, 0.42]}
    data["summary"]["tripped"] = 1
    path.write_text(_complete(data), encoding="utf-8")
    assert "strict" in _ships(run)


def test_tie_is_not_a_pass(tmp_path):
    run = _clean_run(tmp_path)
    path = run / "local_verdict.json"
    data = rep.read_local(path)
    data["rows"]["001_ht01"]["better"] = {}
    path.write_text(_complete(data), encoding="utf-8")
    assert "tie" in _ships(run)


def test_non_hiss_ranked_improvement_is_positive_evidence(tmp_path):
    run = _clean_run(tmp_path)
    path = run / "local_verdict.json"
    data = rep.read_local(path)
    data["rows"]["001_ht01"]["hiss"] = {}
    path.write_text(_complete(data), encoding="utf-8")
    assert _ships(run) == "Verdict: ships."


def test_unfinished_heldout_blocks_even_with_full_count(tmp_path):
    run = _clean_run(tmp_path, heldout=True)
    (run / "heldout_confirm_trips.txt").write_text("P speech trips 0 material 0 / 5 {}", encoding="utf-8")
    assert "no held-out step" in _ships(run)


def test_full_width_clip_with_one_separator(tmp_path):
    run = _clean_run(tmp_path)
    path = run / "local_confirm_trips.txt"
    name = "001_" + "a" * 40
    path.write_text(f"P speech trips 1 material 1 / 4 {{}}\n  {name} *pump 0 -> 9\n# step complete\n", encoding="utf-8")
    assert rep.read_trips(path)["material_clips"] == [name]
    assert name in _ships(run)


def test_abstained_reference_never_contributes_to_median(tmp_path):
    scores = {"x": {"lsd_db": 0.0, "residual_noise_db": 0.0}}
    path = tmp_path / "rv2_reference.json"
    pair = {"S": scores["x"], "P": {**scores["x"], "alignment": {"status": "abstained"}}}
    path.write_text(json.dumps({"one": pair}), encoding="utf-8")
    assert rep.read_rv2(path) is None
