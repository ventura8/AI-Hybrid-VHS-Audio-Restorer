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
    monkeypatch.setattr(hist, "log_msg", lambda message, **_kw: messages.append(message))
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

    def denoise(_at_model):
        raise AssertionError("an empty input reaches no model")

    module.write_denoised(source, tmp_path / "out.wav", denoise)
    data, rate = sf.read(str(tmp_path / "out.wav"), dtype="float32", always_2d=True)
    assert rate == 48000
    assert data.shape == (0, 2)


def _segment_denoise(segment):
    """A stand-in for the model: nonlinear, and reading the whole segment, so a misplaced segment shows."""
    segment = np.asarray(segment, dtype=np.float32)
    return np.tanh(3.0 * segment) * 0.4 + np.float32(np.mean(segment))


def _streamed_and_whole(tmp_path, rate, seconds=30.0, channels=2):
    module = _runner()
    source = tmp_path / f"in{rate}.wav"
    t = np.arange(int(seconds * rate)) / rate
    noise = 0.05 * np.random.default_rng(rate).standard_normal((len(t), channels))
    sf.write(str(source), (0.3 * np.sin(2 * np.pi * 440 * t)[:, None] + noise).astype(np.float32), rate, subtype="FLOAT")
    module.denoise_segment = lambda _tf, _model, segment: _segment_denoise(segment)
    module.write_denoised(source, tmp_path / "whole.wav", lambda at_model: module.denoise_channel(None, None, at_model))
    module.write_streamed(source, tmp_path / "streamed.wav", _segment_denoise)
    read = [sf.read(str(tmp_path / name), dtype="float32", always_2d=True) for name in ("whole.wav", "streamed.wav")]
    assert read[0][1] == read[1][1] == rate
    return read[0][0], read[1][0]


def test_the_block_streamed_denoise_gives_the_whole_file_samples_at_the_model_rate(tmp_path):
    whole, streamed = _streamed_and_whole(tmp_path, 44100)
    np.testing.assert_array_equal(streamed, whole)


def test_the_block_streamed_denoise_gives_the_whole_file_samples_at_48_khz(tmp_path):
    whole, streamed = _streamed_and_whole(tmp_path, 48000)
    assert streamed.shape == whole.shape
    np.testing.assert_array_equal(streamed, whole)


def test_a_resampled_range_is_the_whole_signals():
    module = _runner()
    signal = np.random.default_rng(1).standard_normal(20000).astype(np.float32)
    whole = module._resample(signal, 48000, 44100)
    for first, count in ((0, 500), (7001, 3000), (len(whole) - 100, 400)):
        part = module.resampled_range(lambda a, n: signal[slice(a, a + n)], len(signal), (48000, 44100), first, count)
        np.testing.assert_array_equal(part, whole[slice(first, first + count)])
    assert module.resampled_length(len(signal), 48000, 44100) == len(whole)
