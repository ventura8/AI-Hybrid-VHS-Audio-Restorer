"""Two-pass presets: the configuration table, its validation, the overlay a child reads and the tuning grids."""

import os
import subprocess
import sys

import pytest
import yaml

from modules import config
from modules import two_pass_presets as presets

KNOWN = {"pause_floor_fill_db", "cathar_alpha", "two_pass_enable"}


def test_shipped_presets_are_defined_but_not_enabled():
    assert config.CONFIG["two_pass_candidates"] == []
    assert config.TWO_PASS_CANDIDATES == []
    strong = {"apl_v10", "cathar_final", "cathar_bias4"}
    ladder = {"apl_fill24", "apl_bias15", "apl_v10_lite", "cathar_bias25", "cathar_alpha125"}
    stronger = {"apl_v10_bias3", "apl_v10_bias4", "cathar_final_bias4", "cathar_bias6"}
    planned = {"planned_apl", "planned_cathar"}
    assert set(config.TWO_PASS_PRESETS) == strong | ladder | stronger | planned
    assert config.TWO_PASS_PRESETS["cathar_bias4"] == {"engine": "cathar", "overrides": {"cathar_suppress_noise_bias": 4.0}}


def test_shipped_overrides_are_known_keys():
    defaults, _source = config.load_config()
    for preset in presets.DEFAULT_PRESETS.values():
        assert set(preset["overrides"]) <= set(defaults)


def test_unknown_and_protected_overlay_keys_are_rejected_with_a_warning(capsys):
    raw = {"p": {"engine": "cathar", "overrides": {"cathar_alpha": 1.5, "cathar_alfa": 2, "two_pass_enable": True}}}
    assert presets.normalize_presets(raw, KNOWN)["p"] == {"engine": "cathar", "overrides": {"cathar_alpha": 1.5}}
    out = capsys.readouterr().out
    assert "cathar_alfa" in out
    assert "two_pass_enable" in out


@pytest.mark.parametrize(
    "raw",
    [{"auto_pure_linear": {"engine": "cathar"}}, {"bad name": {"engine": "cathar"}}, {"p": "x"}, {"p": {"engine": "hybrid"}}],
)
def test_invalid_presets_are_dropped(raw, capsys):
    assert presets.normalize_presets(raw, KNOWN) == presets.DEFAULT_PRESETS
    assert "[Warning]" in capsys.readouterr().out


def test_preset_table_falls_back_to_the_shipped_one():
    assert presets.normalize_presets(None, KNOWN) == presets.DEFAULT_PRESETS
    assert presets.normalize_presets(["x"], KNOWN) == presets.DEFAULT_PRESETS


@pytest.mark.parametrize(
    "raw, want",
    [(None, []), ("apl_v10", []), (5, []), (["apl_v10", "nope", "apl_v10", "cathar_final"], ["apl_v10", "cathar_final"])],
)
def test_candidates_are_validated(raw, want):
    assert presets.normalize_candidates(raw, presets.DEFAULT_PRESETS) == want


def test_user_config_is_normalised(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text("two_pass_candidates: [cathar_bias4, ghost]\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    defaults, source = config.load_config()
    assert source == "config.yaml"
    assert defaults["two_pass_candidates"] == ["cathar_bias4"]


def test_overlay_writer_adds_overrides_and_turns_two_pass_off(tmp_path):
    path = presets.write_overlay(tmp_path, {"cathar_alpha": 1.0, "two_pass_enable": True, "extensions": [".mp4"]}, {"cathar_alpha": 1.5})
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert data == {"cathar_alpha": 1.5, "two_pass_enable": False, "two_pass_candidates": [], "extensions": [".mp4"]}


def test_overlay_is_the_config_a_child_reads(tmp_path):
    presets.write_overlay(tmp_path, config.CONFIG, {"cathar_alpha": 1.5})
    code = "from modules import config; print(config.CONFIG['cathar_alpha'], config.TWO_PASS_ENABLE)"
    env = {**os.environ, "PYTHONPATH": str(presets.repo_root()), config.CONFIG_ENV: str(tmp_path / presets.OVERLAY_NAME)}
    out = subprocess.run([sys.executable, "-c", code], cwd=presets.repo_root(), env=env, capture_output=True, text=True, check=True).stdout
    assert out.split() == ["1.5", "False"]


def test_config_yaml_ships_the_code_table():
    shipped = yaml.safe_load((presets.repo_root() / "config.yaml").read_text(encoding="utf-8"))
    assert shipped["two_pass_presets"] == presets.DEFAULT_PRESETS
    assert shipped["two_pass_candidates"] == []


def test_the_lite_preset_changes_only_post_neural_keys():
    from modules import stage_cache_key

    post = set(stage_cache_key.POST_NEURAL_CONFIG_KEYS)
    assert set(presets.DEFAULT_PRESETS["apl_v10_lite"]["overrides"]) <= post
    assert set(presets.DEFAULT_PRESETS["apl_fill24"]["overrides"]) <= post
    assert not set(presets.DEFAULT_PRESETS["apl_bias15"]["overrides"]) <= post


def test_tuning_grids_take_a_list_of_presets():
    from scripts import tune_restoration

    assert not tune_restoration.validate_overrides({"two_pass_candidates": ["apl_v10", "cathar_bias4"]})
    assert "not among" in tune_restoration.validate_overrides({"two_pass_candidates": ["ghost"]})[0]
    assert "expected a list" in tune_restoration.validate_overrides({"two_pass_candidates": "apl_v10"})[0]


@pytest.mark.parametrize("bias", [3.0, 4.0])
def test_the_apl_stronger_steps_are_apl_v10_with_a_higher_bias(bias):
    presets = config.TWO_PASS_PRESETS
    step = presets[f"apl_v10_bias{int(bias)}"]
    assert step["engine"] == "auto_pure_linear"
    assert step["overrides"] == {**presets["apl_v10"]["overrides"], "apl_suppress_noise_bias": bias}


def test_the_cathar_stronger_steps_build_on_their_sources():
    presets = config.TWO_PASS_PRESETS
    assert presets["cathar_final_bias4"]["overrides"] == {**presets["cathar_final"]["overrides"], "cathar_suppress_noise_bias": 4.0}
    assert presets["cathar_bias6"] == {"engine": "cathar", "overrides": {"cathar_suppress_noise_bias": 6.0}}
    assert config.TWO_PASS_CANDIDATES == []
