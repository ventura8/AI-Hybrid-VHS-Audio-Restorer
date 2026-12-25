"""Regression checks for custom configuration, wow tracking and CUDA DTW."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from modules import config, sync, wow_correct


def _configured(settings):
    with (
        patch.object(config, "_find_config_path", return_value=Path("config.yaml")),
        patch.object(config, "_read_user_config", return_value=settings),
    ):
        return config.load_config()[0]


@pytest.mark.parametrize(
    "key",
    ["cathar_declip_confined", "ear_judge_prefer_music", "separator_cache_enable", "two_pass_concurrent_cathar", "two_pass_parallel"],
)
def test_quoted_false_disables_switch(key):
    assert _configured({key: "false"})[key] is False


def test_quoted_false_preserves_model_preset():
    settings = _configured({"two_pass_model_switch": "false", "two_pass_model_candidates": ["deepfilternet3"]})
    assert settings["two_pass_model_switch"] is False
    assert "model_deepfilternet3" in settings["two_pass_candidates"]
    assert settings["two_pass_presets"]["model_deepfilternet3"]["overrides"]["neural_model_switch"] == "deepfilternet3"


# A 1024-sample budget holds 35 complete strides. End on the eighth block, one sample past it, or within the ninth.
@pytest.mark.parametrize("length", [29 * 280, 29 * 280 + 1, 29 * 300, 29 * 300 + 1])
def test_wow_decimation_keeps_one_sample_grid_across_chunks(length):
    mono = np.random.default_rng(42).standard_normal(length)
    with patch.object(wow_correct, "DECIMATE_CHUNK", 16384):
        whole = wow_correct.to_baseband(mono, 44100, 15625, 29)
    with patch.object(wow_correct, "DECIMATE_CHUNK", 1024):
        blocked = wow_correct.to_baseband(mono, 44100, 15625, 29)
    assert len(blocked) == (length + 28) // 29
    np.testing.assert_array_equal(blocked, whole)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_long_gpu_grid_keeps_adjacent_samples_at_tape_end(device):
    """Run the grid sampler on CPU and available CUDA. The expanded view stores only one sample."""
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    width = 2**27 + 16
    audio = torch.ones(1, 1, 1, 1, device=device).expand(1, 1, 1, width)
    positions = np.arange(width - 2, width + 2, dtype=np.float64)
    samples = sync._gpu_warp_block(torch, audio, positions, width, torch.device(device))
    np.testing.assert_allclose(samples[:, 0], [1, 1, 0, 0], atol=1e-6)


def test_gpu_grid_keeps_the_fraction_of_a_position_under_two_to_the_24():
    """Float32 grid coordinates lost it on a file of minutes: a whole position no longer read its own sample."""
    torch = pytest.importorskip("torch")
    width = 2**24 - 64
    block = np.random.default_rng(5).uniform(-0.5, 0.5, 4096).astype(np.float32)
    audio = torch.zeros(1, 1, 1, width)
    start = width // 4 - 4200
    audio[0, 0, 0].narrow(0, start, len(block)).copy_(torch.from_numpy(block))
    positions = np.arange(start, start + len(block), dtype=np.float64)
    samples = sync._gpu_warp_block(torch, audio, positions, width, torch.device("cpu"))
    np.testing.assert_allclose(samples[:, 0], block, atol=1e-6)


def test_rejected_gpu_save_never_reports_success(tmp_path):
    output = tmp_path / "aligned.wav"
    output.write_bytes(b"stale")
    audio = np.zeros((10, 2))
    with (
        patch.object(sync, "_read_for_warp", return_value=(audio, 44100)),
        patch.object(sync, "_apply_warp_gpu", return_value=audio),
        patch.object(sync, "_save_audio_atomic", return_value=False),
        pytest.raises(RuntimeError, match="save"),
    ):
        sync._warp_whole_on_gpu(tmp_path / "input.wav", output, None)
