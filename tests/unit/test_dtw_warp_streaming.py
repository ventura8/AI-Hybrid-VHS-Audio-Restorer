"""The streamed DTW warp equals the whole-array warp it replaced, bit for bit."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf
from scipy import signal as scipy_signal
from scipy.interpolate import interp1d
from scipy.ndimage import map_coordinates

import modules.sync

BLOCK = 64


def _warp_func(num_ref, num_proc, seed):
    """A monotonic DTW-like path with steps and holds, as interp1d sees it."""
    rng = np.random.default_rng(seed)
    target = np.arange(num_ref)
    source = np.minimum(np.cumsum(rng.integers(0, 3, num_ref)), num_proc - 1)
    return interp1d(target, source, kind="linear", fill_value="extrapolate")


def _whole_indices(warp_func, num_frames, ref_len, proc_len):
    """The pre-streaming whole-array map (modules/sync.py before perf/dtw-warp-streaming)."""
    warped = warp_func(np.linspace(0, ref_len - 1, num_frames))
    if len(warped) > 51:
        warped = scipy_signal.savgol_filter(warped, 51, 3)
    source = warped
    source *= num_frames / (proc_len - 1)
    return source


def _blocked_indices(warp_func, num_frames, ref_len, proc_len, block):
    parts = list(modules.sync._warp_index_blocks(warp_func, num_frames, ref_len - 1, proc_len - 1, block))
    assert [p[0] for p in parts] == list(range(0, num_frames, block))
    return np.concatenate([p[2] for p in parts])


LENGTHS = [2, 51, 52, 76, 77, 101, BLOCK - 1, BLOCK, BLOCK + 1, BLOCK + 25, BLOCK + 26, 2 * BLOCK + 50, 5 * BLOCK, 5 * BLOCK + 1, 1777]


@pytest.mark.parametrize("num_frames", LENGTHS)
@pytest.mark.parametrize("block", [BLOCK, 51, 7])
def test_blocked_map_equals_whole_map(num_frames, block):
    """Every length around the block and window edges gives the whole map's bits."""
    warp_func = _warp_func(40, 40, num_frames)
    whole = _whole_indices(warp_func, num_frames, 40, 40)
    blocked = _blocked_indices(warp_func, num_frames, 40, 40, block)
    assert blocked.dtype == whole.dtype
    assert np.array_equal(blocked.view(np.uint64), whole.view(np.uint64))


@pytest.mark.parametrize("num_frames", [1, 2, 3, 100, 1000003])
@pytest.mark.parametrize("ref_len", [1, 2, 41])
def test_grid_block_equals_linspace(num_frames, ref_len):
    """The block grid is linspace's, including its pinned last value and one-frame and zero-step cases."""
    whole = np.linspace(0, ref_len - 1, num_frames)
    for block in (1, 3, 4096):
        parts = [modules.sync._warp_grid_block(a, min(num_frames, a + block), num_frames, ref_len - 1) for a in range(0, num_frames, block)]
        assert np.array_equal(np.concatenate(parts).view(np.uint64), whole.view(np.uint64))


def test_full_size_block_edge_equals_whole_map():
    """Two production-size blocks and one sample past them."""
    num_frames = 2 * modules.sync.WARP_BLOCK + 1
    warp_func = _warp_func(2000, 2000, 7)
    whole = _whole_indices(warp_func, num_frames, 2000, 2000)
    blocked = _blocked_indices(warp_func, num_frames, 2000, 2000, modules.sync.WARP_BLOCK)
    assert np.array_equal(blocked.view(np.uint64), whole.view(np.uint64))


def _run_warp(tmp_path, audio, path, ref_len, proc_len):
    source = tmp_path / "in.wav"
    sf.write(str(source), audio, 44100, subtype="FLOAT" if audio.dtype == np.float32 else "DOUBLE")
    with (
        patch("modules.sync._cuda_ready", return_value=False),
        patch("modules.sync._replace_with_valid_audio", side_effect=lambda temp, final: temp.replace(final)),
        patch("modules.sync.WARP_BLOCK", BLOCK),
        patch("modules.sync._warp_block_cpu", wraps=modules.sync._warp_block_cpu) as warp,
    ):
        modules.sync._warp_aligned_audio(source, tmp_path / "out.wav", path, ref_len, proc_len)
    assert warp.call_count == (len(audio) + BLOCK - 1) // BLOCK
    written, _rate = sf.read(str(tmp_path / "out.wav"), dtype="float32", always_2d=True)
    return written


def _whole_cpu_warp(audio, path, ref_len, proc_len):
    _, unique = np.unique(path[:, 0], return_index=True)
    unique.sort()
    warp_func = interp1d(path[unique, 0], path[unique, 1], kind="linear", fill_value="extrapolate")
    source = _whole_indices(warp_func, len(audio), ref_len, proc_len)
    out = np.zeros(audio.shape, dtype=np.float32)
    for ch in range(audio.shape[1]):
        out[:, ch] = map_coordinates(audio[:, ch], [source], order=3)
    return out


@pytest.mark.parametrize("num_frames", [52, BLOCK, BLOCK + 1, 3 * BLOCK + 25, 1500])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cpu_fallback_output_equals_whole_warp(tmp_path, num_frames, dtype):
    """The CPU fallback writes the whole-array map_coordinates samples bit for bit."""
    rng = np.random.default_rng(num_frames)
    audio = rng.standard_normal((num_frames, 2)).astype(dtype)
    steps = np.minimum(np.cumsum(rng.integers(0, 3, 30)), 29)
    path = np.stack([np.arange(30), steps], axis=1)
    streamed = _run_warp(tmp_path, audio, path, 30, 30)
    whole = _whole_cpu_warp(audio, path, 30, 30)
    assert np.array_equal(streamed.view(np.uint32), whole.view(np.uint32))


def _whole_gpu_warp(torch, audio, source):
    device = torch.device("cuda")
    audio_t = torch.from_numpy(audio.T).double().unsqueeze(0).unsqueeze(2).to(device)
    grid = torch.zeros(1, 1, len(source), 2, device=device, dtype=torch.float64)
    grid[0, 0, :, 0] = 2.0 * torch.from_numpy(source).double().to(device) / (len(audio) - 1) - 1.0
    warped = torch.nn.functional.grid_sample(audio_t, grid, mode="bicubic", padding_mode="zeros", align_corners=True)
    return warped.squeeze(2).squeeze(0).permute(1, 0).cpu().numpy()


def test_gpu_output_equals_whole_warp():
    """On CUDA the blocked grid_sample equals one whole-tape grid_sample in double precision, to float32's last bits."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    num_frames = 3 * BLOCK + 25
    rng = np.random.default_rng(3)
    audio = rng.standard_normal((num_frames, 2)).astype(np.float32)
    warp_func = _warp_func(30, 30, 3)
    source = _whole_indices(warp_func, num_frames, 30, 30)
    streamed = modules.sync._apply_warp_gpu(audio, lambda: modules.sync._warp_index_blocks(warp_func, num_frames, 29, 29, BLOCK))
    np.testing.assert_allclose(streamed, _whole_gpu_warp(torch, audio, source), rtol=0, atol=1e-6)


def test_a_smoothing_failure_is_no_longer_swallowed():
    """Every smoothed block holds a full window (`_smoothing_span`), so savgol cannot fail on its input; an
    unexpected failure now surfaces instead of leaving the block unsmoothed."""
    warp_func = _warp_func(30, 30, 1)
    broken = MagicMock()
    broken.savgol_filter.side_effect = ValueError("no savgol")
    with patch.object(modules.sync, "scipy_signal", broken), pytest.raises(ValueError, match="no savgol"):
        _blocked_indices(warp_func, 200, 30, 30, BLOCK)
