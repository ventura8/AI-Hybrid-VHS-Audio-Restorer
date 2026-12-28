"""The tuning sweep's settings checks (scripts/tune_config_checks.py): overrides against the typed settings, the
probe's material, the engine environment, the materialised config and what a fresh interpreter resolves."""

import json
import types

import yaml

from scripts import tune_config_checks as checks


def test_the_typed_settings_include_every_kind():
    fields = checks.known_config_fields()
    assert fields["two_pass_candidates"][0]
    assert fields["apl_neural_model"] == (str, None, None)
    assert fields["batch_jobs"][0] is int


def test_sound_overrides_have_no_problem():
    fields = {"flag": (bool, None, None), "level": (float, 0.0, 10.0), "mode": ({"a", "b"}, None, None)}
    assert not checks.validate_overrides({"flag": True, "level": 5.0, "mode": "a"}, fields)


def test_each_bad_override_is_named():
    fields = {
        "flag": (bool, None, None),
        "low": (float, 1.0, None),
        "high": (float, None, 2.0),
        "num": (float, None, None),
        "mode": ({0, "x"}, None, None),
        "model": (str, None, None),
        "two_pass_candidates": ({"p1", "p2"}, None, None),
    }
    overrides = {"nope": 1, "flag": 1, "low": 0.5, "high": 3.0, "num": True, "mode": False, "model": "a/b.ckpt"}
    problems = checks.validate_overrides(overrides, fields)
    assert len(problems) == len(overrides)
    assert any("not a setting" in text for text in problems)


def test_a_list_setting_needs_a_list_of_choices():
    fields = {"two_pass_candidates": ({"p1", "p2"}, None, None)}
    assert checks.validate_overrides({"two_pass_candidates": ["p1"]}, fields) == []
    assert "expected a list" in checks.validate_overrides({"two_pass_candidates": "p1"}, fields)[0]
    assert "not among" in checks.validate_overrides({"two_pass_candidates": ["p3"]}, fields)[0]


def test_a_bare_model_name_passes():
    assert checks._typed_problem("model", "model.ckpt", str) is None


def test_the_probe_needs_twenty_times_its_duration():
    grid = {
        "engines": {"c": {"process_mode": "cathar"}, "a": {"process_mode": "auto_pure_linear"}},
        "variants": {"c": {"short": {checks.PROBE_RATIO_KEY: 0.5}, "long": {checks.PROBE_RATIO_KEY: 10.0}, "none": None}},
    }
    manifest = {"excerpts": [{"probed_s": 30.0}]}
    problems = checks.check_probe_material(grid, manifest)
    assert any(text.startswith("c__long") for text in problems)
    assert not any(text.startswith("c__short") for text in problems)


def test_the_engine_env_makes_repo_paths_absolute():
    env = checks.engine_env({"env": {"A": "modules", "B": "not-a-path-xyz"}})
    assert env["A"] == str((checks.REPO / "modules").resolve())
    assert env["B"] == "not-a-path-xyz"
    assert not checks.engine_env({})


def test_the_materialised_config_keeps_unknown_keys():
    text = checks.materialise_config("extra: 1\nprocess_mode: auto\n", "cathar", {"cathar_alpha": 1.5})
    config = yaml.safe_load(text)
    assert config == {"extra": 1, "process_mode": "cathar", "cathar_alpha": 1.5}
    assert yaml.safe_load(checks.materialise_config("", "auto", {}))["process_mode"] == "auto"


def test_the_resolved_config_reads_the_last_line(tmp_path, monkeypatch):
    seen = {}

    def fake_run(command, **kwargs):
        seen.update(kwargs)
        return types.SimpleNamespace(stdout="noise\n" + json.dumps({"a": 1}) + "\n")

    monkeypatch.setattr(checks.subprocess, "run", fake_run)
    assert checks.resolved_config(tmp_path, "python", {"X": "1"}) == {"a": 1}
    assert seen["env"]["X"] == "1"
    assert seen["cwd"] == str(tmp_path)


def test_reverted_overrides_are_named():
    resolved = {"flag": "True", "alpha": 1.0, "name": "x", "other": None}
    overrides = {"flag": True, "alpha": 1.0, "name": "y", "other": 2.0}
    reverted = checks.assert_overrides_resolved(overrides, resolved)
    assert len(reverted) == 2
    assert checks._close("x", "x")
