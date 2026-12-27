"""Tests for the neural model switch (modules/model_switch.py) and where it reaches the chain."""

from pathlib import Path
from unittest.mock import patch

from modules import config, model_switch, processing, stage_cache


def test_defaults_are_off():
    """Neither the switch nor a two-pass model is on, so every output keeps its bytes."""
    assert config.NEURAL_MODEL_SWITCH == ""
    assert config.TWO_PASS_MODEL_CANDIDATES == []
    assert config.DFN_ATTEN_LIM_DB == 24.0
    assert not any(name.startswith(model_switch.PRESET_PREFIX) for name in config.TWO_PASS_CANDIDATES)


def test_normalize_switch():
    """Known names in any case, empty for off, anything else off with a warning."""
    assert model_switch.normalize_switch(" DeepFilterNet3 ") == model_switch.DFN3
    assert model_switch.normalize_switch(None) == ""
    assert model_switch.normalize_switch("") == ""
    assert model_switch.normalize_switch("demucs") == ""


def test_normalize_models():
    """Known names in order, once; a string or another type is no list."""
    raw = ["historical_music", "x", "historical_music", "deepfilternet3"]
    assert model_switch.normalize_models(raw) == ["historical_music", "deepfilternet3"]
    assert model_switch.normalize_models(None) == []
    assert model_switch.normalize_models("deepfilternet3") == []


def test_normalize_adds_presets_and_candidates():
    """Each listed model becomes an APL preset with the switch set, and a candidate once."""
    defaults = {"two_pass_model_candidates": ["deepfilternet3"], "two_pass_presets": {}, "two_pass_candidates": ["model_deepfilternet3"]}
    model_switch.normalize(defaults)
    assert defaults["two_pass_presets"]["model_deepfilternet3"] == {
        "engine": "auto_pure_linear",
        "overrides": {"neural_model_switch": "deepfilternet3"},
    }
    assert defaults["two_pass_candidates"] == ["model_deepfilternet3"]
    assert defaults["neural_model_switch"] == ""


def test_normalize_without_a_preset_table():
    """No table, nothing added."""
    defaults = {"two_pass_model_candidates": ["deepfilternet3"], "two_pass_presets": None}
    model_switch.normalize(defaults)
    assert "two_pass_candidates" not in defaults


def test_config_applies_the_switch():
    """A user config listing a model gets its preset through the real loader."""
    defaults, _ = config.load_config()
    config._apply_user_config(defaults, {"two_pass_model_candidates": ["historical_music"], "neural_model_switch": "bogus"})
    assert "model_historical_music" in defaults["two_pass_candidates"]
    assert defaults["neural_model_switch"] == ""


def test_run_or_routes(tmp_path):
    """Each model goes to its wrapper; off runs the fallback."""
    with patch("modules.dfn_denoise.denoise_or", return_value="dfn") as dfn:
        assert model_switch.run_or("deepfilternet3", "in.wav", tmp_path, lambda: "own", 18.0) == "dfn"
    assert dfn.call_args.args[1] == tmp_path / "dfn3_denoised"
    assert dfn.call_args.args[3] == 18.0
    with patch("modules.historical_music_denoise.denoise_or", return_value="hist"):
        assert model_switch.run_or("historical_music", "in.wav", tmp_path, lambda: "own", 18.0) == "hist"
    assert model_switch.run_or("", "in.wav", tmp_path, lambda: "own", 18.0) == "own"


def test_processing_reaches_the_switch(tmp_path):
    """The chain's neural model runs through the switch, its own model as the fallback."""
    with (
        patch.object(processing._config, "NEURAL_MODEL_SWITCH", ""),
        patch.object(processing, "_chain_neural_model", return_value=Path("own.wav")) as own,
    ):
        assert processing._run_neural_model("s.wav", tmp_path, tmp_path, "m", {}, 1.0) == Path("own.wav")
    own.assert_called_once()
    with (
        patch.object(processing._config, "NEURAL_MODEL_SWITCH", "deepfilternet3"),
        patch("modules.dfn_denoise.denoise_or", return_value=Path("dfn.wav")),
    ):
        assert processing._run_neural_model("s.wav", tmp_path, tmp_path, "m", {}, 1.0) == Path("dfn.wav")


def test_stage_cache_bypasses_a_switched_model():
    """A switched model's weights are outside the model store: the cache stays out of it."""
    with patch.dict(config.CONFIG, {"neural_model_switch": "deepfilternet3"}):
        assert "neural_model_switch" in stage_cache._bypass_reason({"flags": {}})
    with patch.dict(config.CONFIG, {"neural_model_switch": ""}):
        assert stage_cache._bypass_reason({"flags": {}}) is None or "event log" in stage_cache._bypass_reason({"flags": {}})


def test_normalize_leaves_the_models_to_the_region_switch_when_it_is_on():
    """With `two_pass_model_switch` on, two_pass_switch offers the listed models; no preset renders them again."""
    defaults = {"two_pass_model_candidates": ["deepfilternet3"], "two_pass_presets": {}, "two_pass_model_switch": True}
    model_switch.normalize(defaults)
    assert defaults["two_pass_presets"] == {}
    assert "two_pass_candidates" not in defaults
