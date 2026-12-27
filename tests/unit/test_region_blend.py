"""The gain-domain region blend (`modules/region_blend.py`): identity at zero weight, no level bump at a seam."""

import numpy as np
import soundfile as sf

from modules import region_blend as rb

RATE = 16000
SECONDS = 6
WINDOW = int(0.05 * RATE)


def _noise(seed, channels=2):
    return (0.1 * np.random.default_rng(seed).standard_normal((SECONDS * RATE, channels))).astype(np.float32)


def _levels(data):
    """The 50 ms windows' levels in dB."""
    count = len(data) // WINDOW
    return 10.0 * np.log10(np.mean(data[: count * WINDOW].reshape(count, WINDOW, -1) ** 2, axis=(1, 2)) + 1e-20)


def _middle(start_s, stop_s):
    return [(int(start_s * RATE), int(stop_s * RATE))]


def test_zero_weight_returns_the_incumbent_file_itself(tmp_path):
    base = tmp_path / "base.wav"
    sf.write(str(base), _noise(0), RATE, subtype="FLOAT")
    held = base.read_bytes()
    layer = rb.Layer(rb.ArraySource(_noise(1)), [])
    assert rb.blend(base, [layer], tmp_path / "out.wav") == base
    assert base.read_bytes() == held
    assert not (tmp_path / "out.wav").exists()


def test_zero_weight_arrays_are_the_incumbents_exactly():
    base = _noise(0)
    assert np.array_equal(rb.blend_arrays(base, [rb.Layer(rb.ArraySource(_noise(1)), [(5, 5)])], RATE), base)


def test_a_correlated_pair_shows_no_level_bump_across_the_seam():
    base = _noise(0)
    candidate = (0.8 * base + 0.01 * _noise(3)).astype(np.float32)
    out = rb.blend_arrays(base, [rb.Layer(rb.ArraySource(candidate), _middle(2.0, 4.0))], RATE)
    level, held, other = _levels(out), _levels(base), _levels(candidate)
    assert np.max(level - np.maximum(held, other)) <= 0.2
    assert np.min(level - np.minimum(held, other)) >= -0.2


def test_shared_programme_with_independent_hiss_does_not_dip():
    programme = np.repeat(np.sin(np.arange(SECONDS * RATE) * 0.05)[:, None], 2, axis=1).astype(np.float32) * 0.1
    base, candidate = programme + 0.05 * _noise(4), programme + 0.05 * _noise(5)
    out = rb.blend_arrays(base, [rb.Layer(rb.ArraySource(candidate), _middle(2.0, 4.0))], RATE)
    level, held, other = _levels(out), _levels(base), _levels(candidate)
    assert np.max(level - np.maximum(held, other)) <= 0.2
    assert np.min(level - np.minimum(held, other)) >= -0.2


def test_inside_the_region_the_candidate_and_far_outside_the_incumbent_exactly():
    base, candidate = _noise(0), _noise(1)
    out = rb.blend_arrays(base, [rb.Layer(rb.ArraySource(candidate), _middle(2.0, 4.0))], RATE)
    edge = int(1.75 * RATE) - rb.FRAME
    assert np.array_equal(out[:edge], base[:edge])
    inner = slice(int(2.25 * RATE) + rb.FRAME, int(3.75 * RATE) - rb.FRAME)
    assert np.max(np.abs(out[inner] - candidate[inner])) < 1e-5


def test_a_file_blend_matches_the_array_blend(tmp_path):
    base, candidate = _noise(0), _noise(1, channels=1)
    path = tmp_path / "base.wav"
    sf.write(str(path), base, RATE, subtype="FLOAT")
    layer = rb.Layer(rb.ArraySource(candidate), _middle(0.0, 1.0) + _middle(5.5, 6.0))
    out = rb.blend(path, [layer], tmp_path / "out.wav", ramp_s=5.0)
    expected = rb.blend_arrays(base, [layer], RATE, ramp_s=1.0)
    assert np.allclose(sf.read(str(out), dtype="float32")[0], expected, atol=1e-6)


def test_regions_merge_and_ramps_clamp():
    assert rb.merged([(10, 20), (5, 12), (30, 30), (20, 25)]) == [(5, 25)]
    assert rb.clamp_ramp(0.01) == rb.RAMP_MIN_S
    assert rb.clamp_ramp(9) == rb.RAMP_MAX_S
    assert rb.clamp_ramp(0.5) == 0.5


def test_two_layers_meeting_at_an_edge_sum_to_one():
    centres = np.arange(0, 2000, 7, dtype=np.float64)
    layers = [rb.Layer(None, [(0, 1000)]), rb.Layer(None, [(1000, 2000)])]
    weights = rb.frame_weights(centres, layers, 400.0, 2000)
    assert np.allclose(weights.sum(axis=1), 1.0)
    assert weights[0, 0] == 1.0
    assert weights[-1, 1] == 1.0


def test_overlapping_layers_are_scaled_to_one():
    weights = rb.frame_weights(np.array([500.0]), [rb.Layer(None, [(0, 1000)]), rb.Layer(None, [(0, 1000)])], 100.0, 1000)
    assert np.allclose(weights, [[0.5, 0.5]])


def test_opposed_phases_take_the_heavier_sources_phase():
    base = np.ones((1, 1, 3), dtype=complex)
    blended = rb.blend_spectra(base, [-base], np.array([[0.5]]))
    assert np.allclose(blended, base)
    silent = rb.blend_spectra(np.zeros_like(base), [np.zeros_like(base)], np.array([[0.7]]))
    assert np.allclose(silent, 0.0)


def test_sources_read_with_zero_outside_and_channels_follow_the_base(tmp_path):
    source = rb.ArraySource(np.arange(4, dtype=np.float32))
    assert source.read(-2, 8)[:, 0].tolist() == [0, 0, 0, 1, 2, 3, 0, 0]
    assert source.read(10, 2).tolist() == [[0.0], [0.0]]
    assert rb.as_channels(np.ones((3, 1), dtype=np.float32), 2).shape == (3, 2)
    path = tmp_path / "s.wav"
    sf.write(str(path), np.arange(4, dtype=np.float32), RATE, subtype="FLOAT")
    with sf.SoundFile(str(path)) as handle:
        assert rb.read_at(handle, -1, 6)[:, 0].tolist() == [0, 0, 1, 2, 3, 0]
