"""Review fixes to the wow correction (`modules/wow_correct.py`): failure handling and atomic writes."""

from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from modules import memory_guard, wow_correct
from modules.vhs_segments import Scene

RATE = 48000


def _source(tmp_path, seconds=1.0):
    path = tmp_path / "original.wav"
    data = 0.01 * np.random.default_rng(1).standard_normal((int(seconds * RATE), 2))
    sf.write(str(path), data.astype(np.float32), RATE, subtype="FLOAT")
    return path


def _segmentation(seconds=1.0):
    return SimpleNamespace(scenes=[Scene(0, int(seconds * RATE), "recording")])


def _boom(*_args, **_kwargs):
    raise RuntimeError("tracker broke")


def test_a_failed_correction_keeps_the_tape_with_a_warning(monkeypatch, tmp_path):
    monkeypatch.setattr(wow_correct.cfg, "TWO_PASS_WOW_CORRECT", True)
    monkeypatch.setattr(wow_correct, "correct_file", _boom)
    messages = []
    monkeypatch.setattr(wow_correct, "log_msg", lambda text, **kw: messages.append((text, kw.get("level"))))
    source = _source(tmp_path)
    assert wow_correct.apply(source, tmp_path, _segmentation()) == source
    assert messages and messages[-1][1] == "WARNING" and "tracker broke" in messages[-1][0]


def test_an_unrecoverable_failure_still_fails_the_file(monkeypatch, tmp_path):
    monkeypatch.setattr(wow_correct.cfg, "TWO_PASS_WOW_CORRECT", True)
    monkeypatch.setattr(wow_correct, "correct_file", _boom)

    def reraise(exc, _inputs=()):
        raise exc

    monkeypatch.setattr(memory_guard, "reraise_unrecoverable", reraise)
    with pytest.raises(RuntimeError, match="tracker broke"):
        wow_correct.apply(_source(tmp_path), tmp_path, _segmentation())


def test_a_failure_mid_write_leaves_no_partial_and_no_target(monkeypatch, tmp_path):
    source = _source(tmp_path)
    target = tmp_path / "two_pass" / "original_wow.wav"
    target.parent.mkdir()
    monkeypatch.setattr(wow_correct, "correct_span", _boom)
    with pytest.raises(RuntimeError):
        wow_correct.correct_file(source, target, [(0, RATE)])
    assert list(target.parent.iterdir()) == []


def test_a_written_correction_is_published_whole(tmp_path):
    source = _source(tmp_path)
    target = tmp_path / "out.wav"
    wow_correct.correct_file(source, target, [(0, RATE)])
    assert sf.info(str(target)).frames == RATE
    assert [path.name for path in tmp_path.iterdir() if "partial" in path.name] == []


def _reference_pll(baseband, rate):
    """The loop as `_discriminate` and `_advance` step it, one call each per sample."""
    w0 = wow_correct.LOOP_BANDWIDTH_HZ / wow_correct.LOOP_BN_PER_W0
    gains = (wow_correct.LOOP_B3 * w0, wow_correct.LOOP_A3 * w0 * w0, w0**3)
    state = [float(np.angle(baseband[0])), wow_correct._initial_frequency(baseband, rate), 0.0]
    estimate = np.empty(len(baseband))
    for index, value in enumerate(baseband):
        error = wow_correct._discriminate(value.real, value.imag, state[0])
        estimate[index] = state[0] + error
        wow_correct._advance(state, error, gains, 1.0 / rate)
    return estimate


def test_the_inlined_pll_matches_the_stepped_loop_bit_for_bit():
    rng = np.random.default_rng(2)
    times = np.arange(6000) / 1500.0
    baseband = np.exp(1j * (2.0 * np.pi * 3.0 * times + 0.4 * np.sin(2.0 * np.pi * 1.0 * times)))
    baseband = baseband + 0.05 * (rng.standard_normal(6000) + 1j * rng.standard_normal(6000))
    np.testing.assert_array_equal(wow_correct.pll(baseband, 1500.0), _reference_pll(baseband, 1500.0))
    assert len(wow_correct.pll(np.zeros(0, dtype=complex), 1500.0)) == 0


def _whole_resample(context, positions):
    """The resampler as it read before: the whole context padded and cast to float64 at once."""
    padded = np.pad(np.asarray(context, dtype=np.float64), ((wow_correct.TAPS, wow_correct.TAPS), (0, 0)))
    return wow_correct._resample_chunk(padded, positions, wow_correct._sinc_table())


def test_the_chunked_resampler_matches_the_whole_context_read(monkeypatch):
    monkeypatch.setattr(wow_correct, "CHUNK", 1000)
    context = np.random.default_rng(3).standard_normal((5000, 2)).astype(np.float32)
    positions = np.cumsum(np.full(4990, 1.0) + 0.003 * np.sin(np.arange(4990) / 300.0)) - 1.0
    np.testing.assert_array_equal(wow_correct.variable_resample(context, positions), _whole_resample(context, positions))
    assert wow_correct.variable_resample(context, np.zeros(0)).shape == (0, 2)


def test_a_streamed_scene_matches_the_whole_scene_read(monkeypatch, tmp_path):
    """The corrected file is the same whether the scene is copied, mixed and warped in one block or in many."""
    source = tmp_path / "tape.wav"
    times = np.arange(RATE * 6) / RATE
    tape = 0.1 * np.sin(2.0 * np.pi * 440.0 * times)
    sf.write(str(source), np.stack([tape, 0.5 * tape], axis=1).astype(np.float32), RATE, subtype="FLOAT")
    found = (np.arange(0.0, RATE * 6 + 33, 32.0), np.arange(0.0, RATE * 6 + 33, 32.0) * 0.9999)
    monkeypatch.setattr(wow_correct, "warp_knots", lambda *_args: found)
    whole = wow_correct.correct_file(source, tmp_path / "whole.wav", [(RATE, RATE * 5)])
    monkeypatch.setattr(wow_correct, "COPY_BLOCK", 7000)
    monkeypatch.setattr(wow_correct, "CHUNK", 3000)
    blocks = wow_correct.correct_file(source, tmp_path / "blocks.wav", [(RATE, RATE * 5)])
    np.testing.assert_array_equal(sf.read(str(whole))[0], sf.read(str(blocks))[0])


def test_the_streamed_welch_matches_scipy(monkeypatch):
    from scipy.signal import welch

    from modules import wow_spectra

    monkeypatch.setattr(wow_spectra, "BLOCK_FRAMES", 7)
    samples = np.random.default_rng(4).standard_normal(4096 * 40 + 123).astype(np.float32)
    freqs, psd = wow_spectra.streamed_welch(samples, RATE, 4096)
    expected_freqs, expected = welch(samples.astype(np.float64), RATE, nperseg=4096)
    np.testing.assert_array_equal(freqs, expected_freqs)
    np.testing.assert_allclose(psd, expected, rtol=1e-9)
    assert (
        wow_spectra.streamed_welch(samples[:100], RATE, 64)[1].shape == welch(samples[:100].astype(np.float64), RATE, nperseg=64)[1].shape
    )
