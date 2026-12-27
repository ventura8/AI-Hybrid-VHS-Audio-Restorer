"""v1.5.2 review fixes: fallback WARNINGs, the TensorFlow venv's stamp, the idle repair-before-print WARNING and
repair-before-print in the suppressor's output name."""

import subprocess
from pathlib import Path
from unittest.mock import patch

from modules import dfn_denoise, historical_music_denoise, model_switch, reference_suppress, two_pass_group_presets, two_pass_maps


def _levels(calls):
    return [call.kwargs.get("level") for call in calls if "falling back" in call.args[0]]


def test_dfn_missing_model_warns(tmp_path):
    with patch.object(dfn_denoise, "log_msg") as log:
        assert dfn_denoise.load_sessions(tmp_path) is None
    assert _levels(log.call_args_list) == ["WARNING"]


def test_dfn_failure_warns(tmp_path):
    with patch.object(dfn_denoise, "denoise", side_effect=OSError("x")), patch.object(dfn_denoise, "log_msg") as log:
        assert dfn_denoise.denoise_or(tmp_path / "a.wav", tmp_path, lambda: "fb") == "fb"
    assert _levels(log.call_args_list) == ["WARNING"]


def test_historical_missing_warns(tmp_path):
    with patch.object(historical_music_denoise, "log_msg") as log:
        assert historical_music_denoise.denoise(tmp_path / "a.wav", tmp_path, tmp_path / "t", tmp_path / "m") is None
    assert _levels(log.call_args_list) == ["WARNING"]


def test_historical_failure_warns(tmp_path):
    failure = subprocess.CalledProcessError(1, "x")
    with patch.object(historical_music_denoise, "denoise", side_effect=failure), patch.object(historical_music_denoise, "log_msg") as log:
        assert historical_music_denoise.denoise_or(tmp_path / "a.wav", tmp_path, lambda: "fb") == "fb"
    assert _levels(log.call_args_list) == ["WARNING"]


def _venv(root, packages):
    site = root / "Lib" / "site-packages"
    site.mkdir(parents=True, exist_ok=True)
    (root / "pyvenv.cfg").write_text("version = 3.12.0\n", encoding="utf-8")
    for old in site.glob("*.dist-info"):
        old.rmdir()
    for name in packages:
        (site / f"{name}.dist-info").mkdir()
    return root


def test_venv_stamp_moves_with_an_upgrade(tmp_path):
    venv = _venv(tmp_path / "v", ["tensorflow-2.15.0", "numpy-1.26.0"])
    first = two_pass_group_presets.venv_stamp(venv)
    assert two_pass_group_presets.venv_stamp(venv) == first
    _venv(venv, ["tensorflow-2.16.1", "numpy-1.26.0"])
    assert two_pass_group_presets.venv_stamp(venv) != first


def test_venv_stamp_absent(tmp_path):
    assert two_pass_group_presets.venv_stamp(tmp_path / "none") == ["pyvenv.cfg", "missing", "site-packages", "missing"]


def test_model_code_stamp_carries_the_venv_for_the_unet_only():
    with (
        patch.object(two_pass_group_presets, "venv_stamp", return_value=["venv"]),
        patch.object(two_pass_group_presets, "_model_files", return_value=[]),
    ):
        assert two_pass_group_presets.model_code_stamp(model_switch.DFN3) == []
        assert two_pass_group_presets.model_code_stamp("historical") == [["venv"]]


def test_idle_repair_before_print_warns_once():
    two_pass_maps._IDLE_RBP_WARNED.clear()
    cfg = two_pass_maps.cfg
    with patch.object(cfg, "TWO_PASS_REPAIR_BEFORE_PRINT", True), patch.object(cfg, "TWO_PASS_DEFECT_REPAIR", False):
        with patch.object(two_pass_maps, "log_msg") as log:
            assert two_pass_maps._print_map_wanted({}) is False
            assert two_pass_maps._print_map_wanted({}) is False
    assert [call.kwargs.get("level") for call in log.call_args_list] == ["WARNING"]
    two_pass_maps._IDLE_RBP_WARNED.clear()


def test_no_warning_when_off_or_working():
    two_pass_maps._IDLE_RBP_WARNED.clear()
    cfg = two_pass_maps.cfg
    with patch.object(cfg, "TWO_PASS_REPAIR_BEFORE_PRINT", False), patch.object(two_pass_maps, "log_msg") as log:
        two_pass_maps._warn_idle_repair_before_print()
    with patch.object(cfg, "TWO_PASS_REPAIR_BEFORE_PRINT", True), patch.object(cfg, "TWO_PASS_DEFECT_REPAIR", True):
        with patch.object(two_pass_maps, "log_msg") as log2:
            two_pass_maps._warn_idle_repair_before_print()
    assert not log.called
    assert not log2.called


def _target(tmp_path):
    with patch.object(reference_suppress, "is_valid_audio", return_value=True), patch.object(reference_suppress, "log_msg"):
        return reference_suppress.suppress(tmp_path / "s.wav", tmp_path / "r.wav", tmp_path, {"a": 1})


def test_rbp_in_the_suppressor_name_only_when_on(tmp_path):
    off = _target(tmp_path)
    assert off == reference_suppress.target_for(tmp_path / "r.wav", tmp_path, {"a": 1})
    with patch.object(reference_suppress, "TWO_PASS_REPAIR_BEFORE_PRINT", True):
        on = _target(tmp_path)
    assert on != off
    assert isinstance(on, Path)
