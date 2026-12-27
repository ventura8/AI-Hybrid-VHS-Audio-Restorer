"""The streamed CPU DTW warp (each block's spline coefficients prefiltered on its own span plus a margin, read and
written block by block) writes the samples of the whole-track warp it replaced (`_whole_track_warp`, the CPU branch
of `modules/sync.py` before perf/judge-dtw-memory) bit for bit."""

from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
from scipy.interpolate import interp1d
from scipy.ndimage import map_coordinates, spline_filter

import modules.sync

BLOCK = 256
MARGIN = 64


def _source(path, frames, channels, subtype, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(frames)[:, None] / 44100.0
    audio = 0.3 * np.sin(2 * np.pi * 440.0 * t * (1 + np.arange(channels))) + 0.05 * rng.standard_normal((frames, channels))
    sf.write(str(path), audio.astype(np.float32), 44100, subtype=subtype)
    return path


def _warp_path(ref_len, proc_len, seed):
    rng = np.random.default_rng(seed)
    steps = np.minimum(np.cumsum(rng.choice([0, 1, 1, 2], ref_len)), proc_len - 1)
    return np.stack([np.arange(ref_len), steps], axis=1).astype(np.int64)


def _index_blocks(path, frames, ref_len, proc_len):
    _, unique = np.unique(path[:, 0], return_index=True)
    unique.sort()
    warp_func = interp1d(path[unique, 0], path[unique, 1], kind="linear", fill_value="extrapolate")
    return lambda: modules.sync._warp_index_blocks(warp_func, frames, ref_len - 1, proc_len - 1, BLOCK)


def _whole_track_warp(processed_wav, index_blocks):
    """The replaced CPU branch: the whole track read, each channel's whole-track coefficients, one output array."""
    audio, _rate = modules.sync._read_for_warp(processed_wav)
    out = np.zeros(audio.shape, dtype=np.float32)
    for ch in range(audio.shape[1]):
        coeffs = spline_filter(audio[:, ch], 3, output=np.float64, mode="constant")
        for start, stop, indices in index_blocks():
            out[start:stop, ch] = map_coordinates(coeffs, [indices], order=3, mode="constant", prefilter=False, output=audio.dtype)
    return out


@pytest.mark.parametrize("subtype", ["FLOAT", "PCM_24"])
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize(("ref_len", "proc_len"), [(200, 200), (200, 230), (230, 200)])
def test_streamed_warp_writes_the_whole_track_samples(tmp_path, subtype, channels, ref_len, proc_len):
    """Blocks far smaller than the track, a margin of 64 samples, and maps running past either end of the track."""
    frames = 20000 + channels
    src = _source(tmp_path / "p.wav", frames, channels, subtype, ref_len)
    blocks = _index_blocks(_warp_path(ref_len, proc_len, proc_len), frames, ref_len, proc_len)
    with patch("modules.sync.SPLINE_MARGIN", MARGIN):
        modules.sync._warp_aligned_audio_cpu(src, blocks, tmp_path / "out.wav")
    written, rate = sf.read(str(tmp_path / "out.wav"), dtype="float32", always_2d=True)
    assert rate == 44100
    assert sf.info(str(tmp_path / "out.wav")).subtype == "FLOAT"
    whole = _whole_track_warp(src, blocks)
    assert written.shape == whole.shape
    assert np.array_equal(written.view(np.uint32), whole.view(np.uint32))
    assert not (tmp_path / "out.tmp.wav").exists()


@pytest.mark.parametrize(
    ("indices", "span"),
    [
        ([100.2, 180.9], (92, 188)),
        ([-30.0, 3.5], (0, 11)),
        ([990.0, 1040.0], (982, 1000)),
        ([1500.0, 1600.0], (992, 1000)),
        ([1.0, np.nan], (0, 1000)),
    ],
)
def test_the_coefficient_span_covers_the_indices_with_reach(indices, span):
    assert modules.sync._coefficient_span(np.array(indices), 1000) == span


def test_no_cuda_never_reads_the_whole_track(tmp_path):
    src = _source(tmp_path / "p.wav", 30000, 2, "FLOAT")
    with patch("modules.sync._cuda_ready", return_value=False), patch("modules.sync._read_for_warp") as read:
        modules.sync._warp_aligned_audio(src, tmp_path / "out.wav", _warp_path(30, 30, 1), 30, 30)
    read.assert_not_called()
    assert sf.info(str(tmp_path / "out.wav")).frames == 30000


def test_a_failed_gpu_warp_falls_back_to_the_cpu(tmp_path):
    src = _source(tmp_path / "p.wav", 30000, 1, "FLOAT")
    with patch("modules.sync._cuda_ready", return_value=True), patch("modules.sync._apply_warp_gpu", return_value=None):
        modules.sync._warp_aligned_audio(src, tmp_path / "out.wav", _warp_path(30, 30, 1), 30, 30)
    assert sf.info(str(tmp_path / "out.wav")).frames == 30000


def test_cuda_ready_reads_torch_and_survives_its_absence():
    with patch("modules.sync.importlib.import_module", side_effect=ImportError("no torch")):
        assert modules.sync._cuda_ready() is False
    fake = type("Torch", (), {"cuda": type("Cuda", (), {"is_available": staticmethod(lambda: True)})})
    with patch("modules.sync.importlib.import_module", return_value=fake):
        assert modules.sync._cuda_ready() is True


def test_an_invalid_output_is_not_written(tmp_path):
    """A track under 0.1 s is refused by the atomic save's check, as `_save_audio_atomic` refused it."""
    src = _source(tmp_path / "p.wav", 300, 1, "FLOAT")
    blocks = _index_blocks(_warp_path(30, 30, 1), 300, 30, 30)
    with pytest.raises(RuntimeError, match="save"):
        modules.sync._warp_aligned_audio_cpu(src, blocks, tmp_path / "out.wav")
    assert not (tmp_path / "out.wav").exists()
    assert not (tmp_path / "out.tmp.wav").exists()


def test_a_failed_block_removes_the_partial_file(tmp_path):
    src = _source(tmp_path / "p.wav", 3000, 1, "FLOAT")
    blocks = _index_blocks(_warp_path(30, 30, 1), 3000, 30, 30)
    with patch("modules.sync.map_coordinates", side_effect=ValueError("bad block")), pytest.raises(ValueError, match="bad block"):
        modules.sync._warp_aligned_audio_cpu(src, blocks, tmp_path / "out.wav")
    assert not (tmp_path / "out.tmp.wav").exists()
    assert not (tmp_path / "out.wav").exists()
