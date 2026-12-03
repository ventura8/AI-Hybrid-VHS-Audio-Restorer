"""The historical U-Net's failure log and its per-channel streaming (review finding 13)."""

import importlib.util
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from modules import historical_music_denoise as hist

RUNNER = Path(__file__).resolve().parents[2] / "tools" / "historical-denoise" / "run_denoise.py"


def _runner():
    spec = importlib.util.spec_from_file_location("run_denoise_under_test", RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_failed_child_logs_its_stderr_tail(tmp_path, monkeypatch):
    lines = "\n".join(f"line {index}" for index in range(30))
    failure = subprocess.CalledProcessError(1, ["python"], stderr=lines.encode("utf-8"))

    def broken(*_args, **_kwargs):
        raise failure

    messages = []
    monkeypatch.setattr(hist, "denoise", broken)
    monkeypatch.setattr(hist, "log_msg", messages.append)
    assert hist.denoise_or(tmp_path / "in.wav", tmp_path, lambda: "fallback") == "fallback"
    assert "line 29" in messages[-1]
    assert "line 17" not in messages[-1]


def test_the_tail_reads_bytes_text_or_nothing():
    assert hist.stderr_tail(RuntimeError("no stderr")) == ""
    assert hist.stderr_tail(subprocess.TimeoutExpired(["python"], 1.0, stderr="text tail")) == "\n      text tail"


def _whole_file(module, input_wav, denoise):
    """`run` as it read before: the whole file in memory, each channel resampled from it."""
    audio, rate = sf.read(str(input_wav), dtype="float32", always_2d=True)
    out = np.zeros_like(audio)
    for channel in range(audio.shape[1]):
        at_model = module._resample(audio[:, channel], rate, module.MODEL_RATE).astype(np.float32)
        restored = module._resample(denoise(at_model), module.MODEL_RATE, rate)[: len(audio)]
        out[: len(restored), channel] = restored
    return out


def test_the_streamed_channels_give_the_whole_file_samples(tmp_path):
    module = _runner()
    source = tmp_path / "in.wav"
    sf.write(str(source), (0.1 * np.random.default_rng(5).standard_normal((48000, 2))).astype(np.float32), 48000, subtype="FLOAT")

    def denoise(at_model):
        return at_model.astype(np.float64) * 0.5

    module.write_denoised(source, tmp_path / "out.wav", denoise)
    expected = _whole_file(module, source, denoise)
    np.testing.assert_array_equal(sf.read(str(tmp_path / "out.wav"), dtype="float32", always_2d=True)[0], expected)
    np.testing.assert_array_equal(module.read_channel(source, 1, block=1000), sf.read(str(source), dtype="float32")[0][:, 1])


def test_a_zero_length_input_is_written_back_empty(tmp_path):
    module = _runner()
    source = tmp_path / "empty.wav"
    sf.write(str(source), np.zeros((0, 2), dtype=np.float32), 48000, subtype="FLOAT")

    def denoise(at_model):
        raise AssertionError("an empty input reaches no model")

    module.write_denoised(source, tmp_path / "out.wav", denoise)
    data, rate = sf.read(str(tmp_path / "out.wav"), dtype="float32", always_2d=True)
    assert rate == 48000 and data.shape == (0, 2)
