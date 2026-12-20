"""The v1.5.2 model-candidate mark: a `model_<name>` preset or a region alternate naming a model is marked
`model_candidate: true` in its overlay, so a missing or failed model leaves the render out instead of rendering the
chain's own model under the model's name; the whole-tape switch outside two-pass keeps its fallback."""

from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import yaml

from modules import config as cfg
from modules import dfn_denoise, historical_music_denoise, model_switch
from modules import two_pass_group_presets as group_presets
from modules import two_pass_presets as presets
from modules import two_pass_switch as region_switch

MISSING = {
    model_switch.DFN3: (dfn_denoise, "load_sessions"),
    model_switch.HISTORICAL: (historical_music_denoise, "denoise"),
}


def _chain():
    return "chain.wav"


def _fake_child(monkeypatch, tmp_path, model):
    """`presets.run_child` as a child that reads its overlay's mark and runs the switched model, which is missing."""
    module, name = MISSING[model]
    monkeypatch.setattr(module, name, lambda *_args: None)

    def run_child(_source, _where, _engine, _strategy, overlay, _cache, _duration=None):
        data = yaml.safe_load(overlay.read_text(encoding="utf-8"))
        monkeypatch.setitem(cfg.CONFIG, model_switch.CANDIDATE_KEY, data[model_switch.CANDIDATE_KEY])
        monkeypatch.setitem(cfg.CONFIG, "tape_context_dir", "")
        return model_switch.run_or(data[model_switch.SWITCH_KEY], tmp_path / "in.wav", tmp_path, _chain, 24.0)

    monkeypatch.setattr(presets, "run_child", run_child)


@pytest.mark.parametrize("model", sorted(MISSING))
def test_model_preset_with_missing_model_left_out(monkeypatch, tmp_path, model):
    _fake_child(monkeypatch, tmp_path, model)
    monkeypatch.setattr(presets, "seed_from", lambda *_args: None)
    group = SimpleNamespace(renders={}, strategies={"auto_pure_linear": {}})
    name = model_switch.preset_name(model)
    group_presets.render_preset(group, tmp_path / "src.wav", tmp_path, name, model_switch.preset_row(model))
    assert name not in group.renders


@pytest.mark.parametrize("model", sorted(MISSING))
def test_region_alternate_naming_a_model_left_out(monkeypatch, tmp_path, model):
    _fake_child(monkeypatch, tmp_path, model)
    original = tmp_path / "tape.wav"
    sf.write(str(original), np.zeros(800, dtype=np.float32), 8000)
    name = model_switch.preset_name(model)
    monkeypatch.setitem(cfg.TWO_PASS_PRESETS, name, model_switch.preset_row(model))
    monkeypatch.setattr(region_switch, "_runnable", lambda *_args: True)
    incumbent = SimpleNamespace(engine="auto_pure_linear", strategy={})
    assert region_switch._alternate(original, tmp_path, incumbent, (name, 0.1)) is None


def test_marked_leaves_plain_overrides_alone():
    plain = {"apl_expander_depth_db": 9}
    assert model_switch.marked(plain) is plain
    assert model_switch.marked({model_switch.SWITCH_KEY: ""}) == {model_switch.SWITCH_KEY: ""}
    assert model_switch.marked({model_switch.SWITCH_KEY: model_switch.DFN3})[model_switch.CANDIDATE_KEY] is True


def test_key_off_default_is_unmarked():
    assert cfg.CONFIG.get(model_switch.CANDIDATE_KEY) is False


@pytest.mark.parametrize("model", sorted(MISSING))
def test_whole_tape_switch_keeps_the_fallback(monkeypatch, tmp_path, model):
    module, name = MISSING[model]
    monkeypatch.setattr(module, name, lambda *_args: None)
    monkeypatch.setitem(cfg.CONFIG, model_switch.CANDIDATE_KEY, False)
    monkeypatch.setitem(cfg.CONFIG, "tape_context_dir", "")
    assert model_switch.run_or(model, tmp_path / "in.wav", tmp_path, _chain, 24.0) == "chain.wav"


def test_marked_render_without_context_raises(monkeypatch, tmp_path):
    monkeypatch.setitem(cfg.CONFIG, model_switch.CANDIDATE_KEY, True)
    monkeypatch.setitem(cfg.CONFIG, "tape_context_dir", "")
    monkeypatch.setattr(dfn_denoise, "load_sessions", lambda *_args: None)
    with pytest.raises(model_switch.CandidateUnavailable):
        model_switch.run_or(model_switch.DFN3, tmp_path / "in.wav", tmp_path, _chain, 24.0)
