"""`--all-inputs` of the two-pass confirmation driver (`scripts/confirm_presets_inputs.py`): every ia and rv2 input
rendered, no scene count or skip proof, the mode recorded and reported, single-pass keys refused without it."""

import json

import pytest

from scripts import confirm_presets_inputs as inputs_mode
from scripts import confirm_two_pass_presets as driver
from scripts import report_two_pass_confirmation as rep
from scripts import score_reference
from tests.unit.confirm_presets_fakes import FakeMachine, build_world, fake_run
from tests.unit.test_report_two_pass_confirmation import _joined, _run


@pytest.fixture(name="world")
def _world(tmp_path):
    return build_world(tmp_path)


def _main(world, monkeypatch, extra=()):
    machine = FakeMachine(world, False)
    fake_run(monkeypatch, machine)
    monkeypatch.setattr(score_reference, "score_pair", lambda target, wav: {"lsd_db": 1.0, "residual_noise_db": -30.0})
    monkeypatch.setattr(driver, "busy", lambda: [])
    monkeypatch.setattr(driver, "REPO", world["incumbent"])
    roots = ["--incumbent-repo", str(world["incumbent"]), "--night-root", str(world["night"]), "--work-root", str(world["work"])]
    driver.main(["apl_v10", *roots, *extra])
    log = (world["work"] / "confirm.log").read_text(encoding="utf-8")
    return world["work"] / "apl_v10", log, machine.calls


def _ia_scene_counts(calls):
    """The machine's calls that count the ia set's scenes."""
    return [call for call in calls if "scenes_ia" in json.dumps([str(part) for part in call])]


def _expected(out, kind):
    return json.loads((out / f"{kind}_summary.json").read_text(encoding="utf-8"))["expected"]


def _inputs_at(lines):
    return [i for i, line in enumerate(lines) if line.startswith("Inputs:")]


def _all_inputs_run(world, monkeypatch):
    (world["incumbent"] / "artifacts" / "realistic-v2" / "en" / "one_target.wav").write_bytes(b"t")
    return _main(world, monkeypatch, ["--steps", "ia,rv2", "--all-inputs"])


def test_all_inputs_records_its_mode_and_proves_no_skip(world, monkeypatch):
    out, _log, calls = _all_inputs_run(world, monkeypatch)
    assert inputs_mode.read(out) == {"ia": "all", "rv2": "all"}
    assert not list(out.glob("*_skip_proof.json"))
    assert not _ia_scene_counts(calls)


def test_all_inputs_renders_and_counts_every_input(world, monkeypatch):
    out, log, _calls = _all_inputs_run(world, monkeypatch)
    assert "ia: --all-inputs: rendering all 2 inputs on both sides" in log
    assert "rv2: --all-inputs: rendering all 2 inputs" in log
    assert (_expected(out, "ia"), _expected(out, "rv2")) == (2, 2)


def test_the_default_run_keeps_its_files_and_skips_one_scene_inputs(world, monkeypatch):
    out, log, _calls = _main(world, monkeypatch, ["--steps", "ia,rv2"])
    assert not (out / inputs_mode.MODE_FILE).exists()
    assert (out / "ia_skip_proof.json").exists()
    assert "ia: 1 of 2 inputs read 2+ scenes" in log
    assert "--all-inputs" not in log


def test_a_single_pass_key_is_refused_without_all_inputs(world, monkeypatch):
    with pytest.raises(SystemExit, match="crt_detect_mode changes the single pass too, so the ia, rv2 step"):
        _main(world, monkeypatch, ["--steps", "local,ia,rv2", "--feature", "crt_detect_mode=welch"])


def test_check_features_allows_local_holdout_and_all_inputs():
    inputs_mode.check_features({"scanner_mains_vote": "family"}, "local,holdout", False)
    inputs_mode.check_features({"scanner_mains_vote": "family"}, "ia", True)
    inputs_mode.check_features({"two_pass_defect_map": True}, "ia,rv2", False)
    assert inputs_mode.single_pass_keys(["azimuth_estimate_method", "x", "crt_detect_mode"]) == [
        "azimuth_estimate_method",
        "crt_detect_mode",
    ]


@pytest.mark.parametrize(
    "key",
    [
        "hum_cancel_family_guard",
        "suppress_masking_floor",
        "suppress_cepstral_smoothing",
        "suppress_omlsa_gain",
        "reference_suppress_soft_guard",
        "two_pass_wow_correct",
        "two_pass_wow_hum_confirm",
    ],
)
def test_stage_switches_that_run_on_one_scene_tapes_are_single_pass_keys(key):
    assert inputs_mode.single_pass_keys([key, "two_pass_tracked_print"]) == [key]
    inputs_mode.check_features({key: True}, "local,holdout", False)
    inputs_mode.check_features({key: True}, "ia,rv2", True)
    with pytest.raises(SystemExit, match=f"{key} changes the single pass too, so the ia step"):
        inputs_mode.check_features({key: True}, "local,ia", False)


def test_record_sets_and_clears_without_creating(tmp_path):
    inputs_mode.record(tmp_path, "ia", False)
    assert not (tmp_path / inputs_mode.MODE_FILE).exists()
    inputs_mode.record(tmp_path, "ia", True)
    inputs_mode.record(tmp_path, "rv2joined", True)
    assert inputs_mode.every_input(tmp_path, "rv2joined")
    assert not inputs_mode.every_input(tmp_path, "rv2")
    inputs_mode.record(tmp_path, "rv2", False)
    inputs_mode.record(tmp_path, "ia", False)
    assert inputs_mode.read(tmp_path) == {"rv2joined": "all"}


def _report_run(tmp_path):
    run = _run(tmp_path)
    _joined(run, 0.0)
    return run, rep.run_section(run)


def test_a_default_report_has_no_inputs_line(tmp_path):
    run, default = _report_run(tmp_path)
    assert not _inputs_at(default)
    assert inputs_mode.report_lines(run) == []
    assert "Realistic-v2: 2 multi-scene fixtures, median LSD move +0.00 dB, residual noise +0.00 dB." in default


def test_the_report_names_the_mode_when_recorded(tmp_path):
    run, _default = _report_run(tmp_path)
    inputs_mode.record(run, "rv2", True)
    inputs_mode.record(run, "rv2joined", True)
    text = rep.run_section(run)
    assert "Inputs: rv2, rv2joined rendered every input on both sides (--all-inputs: no one-scene skip, no skip proof)." in text
    assert "Realistic-v2: 2 fixtures, median LSD move +0.00 dB, residual noise +0.00 dB." in text
    assert "Realistic-v2 joined: 2 fixtures, median LSD move +0.00 dB, residual noise +0.00 dB." in text


def test_the_mode_changes_only_its_own_lines(tmp_path):
    run, default = _report_run(tmp_path)
    inputs_mode.record(run, "rv2", True)
    inputs_mode.record(run, "rv2joined", True)
    text = rep.run_section(run)
    at = _inputs_at(text)[0]
    text.pop(at)
    text.pop(at)
    rest = text
    assert "|".join(rest).replace(": 2 fixtures", ": 2 multi-scene fixtures") == "|".join(default)
