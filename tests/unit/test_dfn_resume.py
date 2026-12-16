"""DFN3 resume identities across the spectral cancellation fix."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from modules import dfn_denoise, model_switch, processing, two_pass, two_pass_group_presets, two_pass_incumbent, two_pass_switch
from modules.two_pass_stamps import config_digest, fingerprint

FOLDER = Path("work")
SOURCE = FOLDER / "in.wav"
SWITCH = {model_switch.SWITCH_KEY: model_switch.DFN3}
APL = two_pass.APL


def test_cleanup_rejects_pre_guard_wav_then_reuses_new_result(monkeypatch):
    """Simulate a valid cleanup WAV left by an interrupted speech restore, with the same mains filter."""
    cleanup = "bandreject=f=50:t=q:w=30"
    cached = set()
    monkeypatch.setattr(processing, "is_valid_audio", cached.__contains__)
    compute = Mock(side_effect=lambda _source, target, *_args: target)
    monkeypatch.setattr(processing, "_run_dsp_filter_file", compute)
    legacy = processing._render_cleanup(FOLDER / "dfn3_in.wav", FOLDER, cleanup, None)
    cached.add(legacy)
    compute.reset_mock()
    current = dfn_denoise.target_path(SOURCE, FOLDER)
    result = processing._render_cleanup(current, FOLDER, cleanup, None)
    assert result != legacy
    cached.add(result)
    assert processing._render_cleanup(current, FOLDER, cleanup, None) == result
    compute.assert_called_once_with(current, result, cleanup, "Post-Denoise Residual Cleanup", None)


def test_attenuation_changes_the_downstream_identity():
    assert dfn_denoise.target_path(SOURCE, FOLDER, 18.0) != dfn_denoise.target_path(SOURCE, FOLDER)


def _group_stamp(monkeypatch):
    monkeypatch.setattr(two_pass, "stamp_maps", lambda _group: [])
    return two_pass._group_stamp(two_pass.Group((0,), [], engine=APL), 0, (), [])


def _incumbent_stamp(monkeypatch):
    prepare = Mock()
    monkeypatch.setattr(two_pass_incumbent, "fresh_dir", prepare)
    monkeypatch.setattr(two_pass_incumbent, "write_timeline", Mock())
    two_pass_incumbent.render_incumbent(SOURCE, FOLDER, APL, {}, 1.0)
    return prepare.call_args.args[1]


def _alternate_stamp(monkeypatch):
    prepare = Mock()
    monkeypatch.setattr(two_pass_switch, "fresh_dir", prepare)
    incumbent = SimpleNamespace(engine=APL, strategy={})
    two_pass_switch._render_alternate(SOURCE, FOLDER / "region", incumbent, (APL, {}, 1.0))
    return prepare.call_args.args[1]


def _preset_stamp(_monkeypatch):
    return two_pass_group_presets._preset_stamp("p", {"engine": APL, "overrides": {"dfn_atten_lim_db": 18}}, {})


@pytest.mark.parametrize("stamp", [_group_stamp, _incumbent_stamp, _alternate_stamp, _preset_stamp])
def test_configured_dfn_wrapper_change_invalidates_render(monkeypatch, stamp):
    monkeypatch.setattr(two_pass.cfg, "CONFIG", SWITCH.copy())
    monkeypatch.setattr(two_pass, "render", Mock(return_value=SOURCE))
    monkeypatch.setattr(two_pass_switch.sf, "info", lambda _path: SimpleNamespace(frames=48000))
    mark = Mock(return_value="before")
    monkeypatch.setattr(two_pass_group_presets, "model_code_stamp", mark)
    old = stamp(monkeypatch)
    mark.return_value = "after"
    assert stamp(monkeypatch) != old
    mark.assert_called_with(model_switch.DFN3)


def test_disabled_switch_preserves_default_stamps(monkeypatch):
    config = {model_switch.SWITCH_KEY: "", "apl_neural_model": "speech.onnx"}
    monkeypatch.setattr(two_pass.cfg, "CONFIG", config)
    monkeypatch.setattr(two_pass_group_presets, "named_model_stamp", lambda model: [model, "weights"])
    assert two_pass_group_presets.configured_model_stamps(APL) == [[["speech.onnx", "weights"]]]
    assert _group_stamp(monkeypatch) == fingerprint([], 0, [0], [], [], fingerprint(config), [["speech.onnx", "weights"]])
    assert two_pass_switch._model_stamp({}) == []


@pytest.mark.parametrize("engine, overrides", [(APL, {"neural_model_switch": ""}), (two_pass.CATHAR, {})])
def test_inactive_preset_does_not_inherit_dfn(monkeypatch, engine, overrides):
    monkeypatch.setattr(two_pass.cfg, "CONFIG", SWITCH.copy())
    preset = {"engine": engine, "overrides": overrides}
    assert two_pass_group_presets._preset_stamp("p", preset, {}) == fingerprint("p", preset, {}, config_digest())
