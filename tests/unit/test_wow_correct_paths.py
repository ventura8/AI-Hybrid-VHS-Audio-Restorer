"""Failure, cleanup and copy paths of `modules/wow_correct.py`: a failed or refused correction leaves the tape as it is."""

import math

import numpy as np
import pytest
import soundfile as sf

from modules import memory_guard, wow_correct
from modules.vhs_segments import Scene

RATE = 48000


def _write(path, data):
    sf.write(str(path), np.asarray(data, dtype=np.float32), RATE, subtype="FLOAT")
    return path


def _noise(frames, channels=2, seed=3):
    return 0.05 * np.random.default_rng(seed).standard_normal((frames, channels)).astype(np.float32)


def _logged(monkeypatch):
    lines = []
    monkeypatch.setattr(wow_correct, "log_msg", lambda msg, level="INFO": lines.append((level, msg)))
    return lines


def _segmentation(stop):
    return type("Segmentation", (), {"scenes": [Scene(0, stop, "recording")]})()


def _raise(exc):
    def failing(*_args, **_kwargs):
        raise exc

    return failing


def test_a_failed_correction_leaves_the_tape_and_drops_a_stale_time_map(monkeypatch, tmp_path):
    """The tape goes on as it is, with a WARNING; a time map left from an earlier run is removed, so no later step
    maps pass 1's positions through a warp that was never applied."""
    monkeypatch.setattr(wow_correct.cfg, "TWO_PASS_WOW_CORRECT", True)
    monkeypatch.setattr(wow_correct, "correct_file", _raise(RuntimeError("boom")))
    lines = _logged(monkeypatch)
    stale = tmp_path / "two_pass" / wow_correct.WARP_NAME
    stale.parent.mkdir()
    stale.write_bytes(b"old warp")
    original = tmp_path / "original.wav"
    assert wow_correct.apply(original, tmp_path, _segmentation(RATE)) is original
    assert (bool(stale.exists()), bool(lines), lines[-1][0]) == (False, True, "WARNING")
    assert "boom" in lines[-1][1]
    assert wow_correct.corrected_or_none(original, tmp_path, _segmentation(RATE)) is None


def test_an_unrecoverable_failure_fails_the_file(monkeypatch, tmp_path):
    """An error `memory_guard` says must fail the file is raised, not swallowed into a WARNING."""
    monkeypatch.setattr(wow_correct.cfg, "TWO_PASS_WOW_CORRECT", True)
    monkeypatch.setattr(wow_correct, "correct_file", _raise(MemoryError("out")))
    monkeypatch.setattr(memory_guard, "_must_fail", lambda exc, _inputs: isinstance(exc, MemoryError))
    segmentation = _segmentation(RATE)
    with pytest.raises(MemoryError):
        wow_correct.apply(tmp_path / "original.wav", tmp_path, segmentation)


def test_a_copy_without_a_time_map_is_removed(monkeypatch, tmp_path):
    """No scene warped: the corrected file is a plain copy, so it is deleted and the caller reads the original."""
    monkeypatch.setattr(wow_correct.cfg, "TWO_PASS_WOW_CORRECT", True)
    written = []

    def plain_copy(_source, target, _bounds):
        target.write_bytes(b"copy")
        written.append(target)
        return target

    monkeypatch.setattr(wow_correct, "correct_file", plain_copy)
    lines = _logged(monkeypatch)
    assert wow_correct.corrected_or_none(tmp_path / "original.wav", tmp_path, _segmentation(RATE)) is None
    assert written
    assert not written[0].exists()
    assert "No scene held wow" in lines[-1][1]


def test_overlapping_scenes_are_not_corrected(monkeypatch, tmp_path):
    """Two scenes sharing frames would write them twice and lengthen the tape: the source is returned, no target is
    written and a stale time map is removed."""
    source = _write(tmp_path / "original.wav", _noise(RATE))
    target = tmp_path / "out.wav"
    stale = tmp_path / wow_correct.WARP_NAME
    stale.write_bytes(b"old warp")
    lines = _logged(monkeypatch)
    assert wow_correct.correct_file(source, target, [(0, 30000), (20000, RATE)]) == source
    assert not target.exists()
    assert not stale.exists()
    assert lines[-1][0] == "WARNING"


def test_scene_mono_is_the_channel_mean_zero_padded_past_the_end(monkeypatch, tmp_path):
    """Read in blocks, it equals the whole scene's channel mean, and frames past the file read as silence."""
    monkeypatch.setattr(wow_correct, "COPY_BLOCK", 1000)
    data = _noise(4500)
    source = _write(tmp_path / "s.wav", data)
    with sf.SoundFile(str(source)) as reader:
        mono = wow_correct.scene_mono(reader, 500, 5000)
        lazy = np.asarray(wow_correct.SceneMono(reader, 500, 5000))
    assert mono.dtype == np.float32
    assert len(mono) == 4500
    np.testing.assert_array_equal(mono[:4000], data[500:].mean(axis=1))
    np.testing.assert_array_equal(mono[4000:], 0.0)
    np.testing.assert_array_equal(mono, lazy)


def test_a_scene_without_whine_is_copied_sample_for_sample(tmp_path):
    """A refused scene keeps its exact samples and length, so the A/V sync holds."""
    data = _noise(RATE * 2)
    source = _write(tmp_path / "original.wav", data)
    target = wow_correct.correct_file(source, tmp_path / "out.wav", [(RATE // 2, RATE + RATE // 2)])
    out, _rate = sf.read(str(target), dtype="float32", always_2d=True)
    np.testing.assert_array_equal(out, data)


def test_a_scene_that_cannot_be_tracked_is_copied(monkeypatch, tmp_path):
    """A tracking error is one scene's WARNING: the scene is copied unchanged and the rest goes on."""
    monkeypatch.setattr(wow_correct, "warp_knots", _raise(ValueError("bad scene")))
    lines = _logged(monkeypatch)
    data = _noise(RATE)
    source = _write(tmp_path / "original.wav", data)
    target = wow_correct.correct_file(source, tmp_path / "out.wav", [(0, RATE)])
    out, _rate = sf.read(str(target), dtype="float32", always_2d=True)
    np.testing.assert_array_equal(out, data)
    assert any(level == "WARNING" and "scene 1" in msg and "bad scene" in msg for level, msg in lines)


def test_an_unrecoverable_tracking_error_fails_the_file(monkeypatch, tmp_path):
    monkeypatch.setattr(wow_correct, "warp_knots", _raise(MemoryError("out")))
    monkeypatch.setattr(memory_guard, "_must_fail", lambda exc, _inputs: isinstance(exc, MemoryError))
    source = _write(tmp_path / "original.wav", _noise(RATE))
    with pytest.raises(MemoryError):
        wow_correct.correct_file(source, tmp_path / "out.wav", [(0, RATE)])


def test_no_line_rate_under_the_nyquist_finds_no_whine():
    """At 24 kHz the line rates lie above Nyquist: no search band, no whine."""
    assert wow_correct.whine_centre(np.random.default_rng(1).standard_normal(24000), 24000) is None


def test_the_inlined_pll_matches_its_discriminator_and_loop_step():
    """`pll` inlines `_discriminate` and `_advance`: the step-by-step loop gives the same estimate, bit for bit."""
    rate = 1500.0
    times = np.arange(3000) / rate
    rng = np.random.default_rng(2)
    baseband = np.exp(1j * (2.0 * math.pi * 3.0 * times + 0.4 * np.sin(2.0 * math.pi * 2.0 * times)))
    baseband = baseband + 0.05 * (rng.standard_normal(3000) + 1j * rng.standard_normal(3000))
    w0 = wow_correct.LOOP_BANDWIDTH_HZ / wow_correct.LOOP_BN_PER_W0
    gains = (wow_correct.LOOP_B3 * w0, wow_correct.LOOP_A3 * w0 * w0, w0**3)
    state = [float(np.angle(baseband[0])), wow_correct._initial_frequency(baseband, rate), 0.0]
    expected = []
    for sample in baseband:
        error = wow_correct._discriminate(sample.real, sample.imag, state[0])
        expected.append(state[0] + error)
        wow_correct._advance(state, error, gains, 1.0 / rate)
    assert wow_correct.pll(baseband, rate).tolist() == expected


def test_a_band_never_locked_reads_no_tracker_noise():
    """With no block over `LOCK_SNR_DB` there is no locked noise to measure: 0, so only `MIN_WOW` decides."""
    rng = np.random.default_rng(4)
    baseband = rng.standard_normal(3000) + 1j * rng.standard_normal(3000)
    assert wow_correct.tracker_noise(baseband, np.zeros(3000), 1500.0, 15734.26) == 0.0
