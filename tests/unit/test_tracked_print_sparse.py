"""The tracked print's scene weights held sparse: the same plan as the dense (frames, scenes) matrix, in O(frames)."""

import tracemalloc

import numpy as np
import pytest

from modules import reference_suppress

HOP_S = 1024 / 44100.0


def _scenes(lengths):
    return np.repeat(np.arange(len(lengths)), lengths)


CASES = {
    "many_cuts": _scenes([40, 25, 60, 18, 33, 70, 22, 45]),
    "cuts_a_few_frames_apart": _scenes([30, 2, 1, 3, 1, 4, 40]),
    "one_scene": np.zeros(120, dtype=np.int64),
    "single_frame": np.zeros(1, dtype=np.int64),
    "every_frame": np.arange(12),
}


def _dense_and_sparse(scenes, hop):
    times = np.arange(len(scenes)) * hop
    count = int(scenes.max(initial=0)) + 1
    return reference_suppress.ramp(reference_suppress.scene_weights(scenes, count), times), reference_suppress.ramped_scenes(scenes, times)


@pytest.mark.parametrize("hop", [HOP_S, 0.05, 0.13, 0.5])
@pytest.mark.parametrize("name", sorted(CASES))
def test_sparse_matches_dense_plan(name, hop):
    """Per frame the noise factor and the peak read the same as the dense weights, within 1e-12."""
    scenes = CASES[name]
    dense, sparse = _dense_and_sparse(scenes, hop)
    raises = 1.0 + np.random.default_rng(7).random((int(scenes.max()) + 1, 9)) * 3.0
    scale = np.linspace(1.0, 2.0, len(scenes))
    dense_plan = reference_suppress.FramePlan(scale, dense, raises, {})
    sparse_plan = reference_suppress.FramePlan(scale, sparse, raises, {})
    for frame in range(len(scenes)):
        assert np.max(np.abs(dense_plan.noise_factor(frame) - sparse_plan.noise_factor(frame))) <= 1e-12
    assert abs(dense_plan.peak_db() - sparse_plan.peak_db()) <= 1e-12


def test_sparse_empty_input():
    """No frame: no weight."""
    weights = reference_suppress.ramped_scenes(np.zeros(0, dtype=np.int64), np.zeros(0))
    assert weights.index.shape[0] == 0
    assert weights.weight.shape[0] == 0


def test_dense_weights_convert_to_their_non_zero_entries():
    """Dense weights given to the plan keep their values."""
    dense = np.array([[1.0, 0.0, 0.0], [0.25, 0.75, 0.0], [0.0, 0.0, 1.0]])
    weights = reference_suppress.SceneWeights.of(dense)
    assert weights.index.shape == (3, 2)
    assert np.allclose(weights.dot(np.array([1.0, 2.0, 3.0])), dense @ np.array([1.0, 2.0, 3.0]))
    assert reference_suppress.SceneWeights.of(weights) is weights


def test_sparse_memory_is_linear_in_frames():
    """A 3 h tape (465,000 frames) with 200 scenes stays within a small multiple of the frame count, where the dense
    matrix took 744 MB a copy."""
    frames = 465_000
    scenes = np.searchsorted(np.linspace(0, frames, 201)[1:-1], np.arange(frames), side="right")
    times = np.arange(frames) * HOP_S
    tracemalloc.start()
    weights = reference_suppress.ramped_scenes(scenes, times)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert weights.index.shape[1] <= 2
    assert peak < 128 * frames


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
