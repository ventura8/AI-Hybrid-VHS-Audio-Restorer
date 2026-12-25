"""The v1.5.2 model-switch fixes: a candidate never runs the chain's model under a switched name, switched presets'
stamps follow the wrapper code and weights, and the historical runner writes RF64 past 4 GiB."""

import importlib.util
import subprocess
from pathlib import Path

import pytest

from modules import config as cfg
from modules import dfn_denoise, historical_music_denoise, model_switch
from modules import two_pass_group_presets as group_presets

RUNNER = Path(__file__).resolve().parents[2] / "tools" / "historical-denoise" / "run_denoise.py"


@pytest.fixture(name="candidate")
def _candidate(monkeypatch, tmp_path):
    """A two-pass switch candidate render: `tape_context_dir` set."""
    monkeypatch.setitem(cfg.CONFIG, "tape_context_dir", str(tmp_path / "ctx"))


def _chain():
    return "chain.wav"


def _raises(exc):
    def run(*_args, **_kwargs):
        raise exc

    return run


def test_missing_dfn_gives_no_candidate(candidate, monkeypatch, tmp_path):
    monkeypatch.setattr(dfn_denoise, "load_sessions", lambda *_args: None)
    with pytest.raises(model_switch.CandidateUnavailable):
        model_switch.run_or(model_switch.DFN3, tmp_path / "in.wav", tmp_path, _chain, 24.0)


def test_missing_historical_gives_no_candidate(candidate, monkeypatch, tmp_path):
    monkeypatch.setattr(historical_music_denoise, "denoise", lambda *_args: None)
    with pytest.raises(model_switch.CandidateUnavailable):
        model_switch.run_or(model_switch.HISTORICAL, tmp_path / "in.wav", tmp_path, _chain, 24.0)


@pytest.mark.parametrize("exc", [ValueError("bad"), OSError("gone")])
def test_dfn_failure_gives_no_candidate(candidate, monkeypatch, tmp_path, exc):
    monkeypatch.setattr(dfn_denoise, "denoise", _raises(exc))
    with pytest.raises(model_switch.CandidateUnavailable):
        model_switch.run_or(model_switch.DFN3, tmp_path / "in.wav", tmp_path, _chain, 24.0)


@pytest.mark.parametrize("exc", [ValueError("bad"), OSError("gone"), subprocess.CalledProcessError(1, "runner")])
def test_historical_failure_gives_no_candidate(candidate, monkeypatch, tmp_path, exc):
    monkeypatch.setattr(historical_music_denoise, "denoise", _raises(exc))
    with pytest.raises(model_switch.CandidateUnavailable):
        model_switch.run_or(model_switch.HISTORICAL, tmp_path / "in.wav", tmp_path, _chain, 24.0)


def test_whole_tape_switch_keeps_the_fallback(monkeypatch, tmp_path):
    monkeypatch.setitem(cfg.CONFIG, "tape_context_dir", "")
    monkeypatch.setattr(historical_music_denoise, "denoise", _raises(OSError("gone")))
    assert model_switch.run_or(model_switch.HISTORICAL, tmp_path / "in.wav", tmp_path, _chain, 24.0) == "chain.wav"


def test_candidate_off_switch_runs_the_chain(candidate, tmp_path):
    assert model_switch.run_or("", tmp_path / "in.wav", tmp_path, _chain, 24.0) == "chain.wav"


def test_plain_preset_stamp_uses_override_aware_digest():
    preset = {"engine": "auto_pure_linear", "overrides": {"apl_expander_depth_db": 9}}
    expected = group_presets.fingerprint("p", preset, {}, group_presets.config_digest(preset["overrides"]))
    assert group_presets._preset_stamp("p", preset, {}) == expected


@pytest.mark.parametrize("model", [model_switch.DFN3, model_switch.HISTORICAL])
def test_switched_stamp_follows_the_code(monkeypatch, tmp_path, model):
    preset = {"engine": "auto_pure_linear", "overrides": {"neural_model_switch": model}}
    wrapper = tmp_path / "wrapper.py"
    wrapper.write_text("a", encoding="utf-8")
    monkeypatch.setattr(group_presets, "_model_files", lambda _model: [wrapper, tmp_path / "absent.bin"])
    before = group_presets._preset_stamp("s", preset, {})
    wrapper.write_text("b", encoding="utf-8")
    assert group_presets._preset_stamp("s", preset, {}) != before


def test_weights_marked_by_size_and_content(monkeypatch, tmp_path):
    weights = tmp_path / "w.bin"
    weights.write_bytes(b"0" * 16)
    monkeypatch.setattr(group_presets, "CODE_HASH_MAX_BYTES", 8)
    marks = group_presets._file_marks(weights)
    assert marks == ["w.bin", 16, group_presets.hashlib.sha256(b"0" * 16).hexdigest()]


def test_dfn_files_are_exactly_the_wrapper_config_and_networks():
    names = {path.name for path in group_presets._model_files(model_switch.DFN3)}
    assert names == {"dfn_denoise.py", "config.ini", "enc.onnx", "erb_dec.onnx", "df_dec.onnx"}
    assert group_presets.model_code_stamp(model_switch.DFN3)


def test_historical_files_name_the_wrapper_and_runner():
    names = {path.name for path in group_presets._model_files(model_switch.HISTORICAL)}
    assert {"historical_music_denoise.py", "run_denoise.py"} <= names
    assert group_presets.model_code_stamp(model_switch.HISTORICAL)


@pytest.mark.parametrize(
    ("model", "expected", "unrelated"),
    [
        (model_switch.DFN3, {"dfn_denoise.py"}, {"historical_music_denoise.py", "run_denoise.py"}),
        (model_switch.HISTORICAL, {"historical_music_denoise.py", "run_denoise.py"}, {"dfn_denoise.py"}),
    ],
)
def test_model_files_name_only_the_model_dependencies(model, expected, unrelated):
    names = {path.name for path in group_presets._model_files(model)}
    assert expected <= names
    assert names.isdisjoint(unrelated)
    assert group_presets.model_code_stamp(model)


def test_runner_chooses_rf64_past_4_gib():
    spec = importlib.util.spec_from_file_location("hist_runner", RUNNER)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    assert runner._sf_format(48000, 2) == "WAV"
    assert runner._sf_format(600_000_000, 2) == "RF64"
