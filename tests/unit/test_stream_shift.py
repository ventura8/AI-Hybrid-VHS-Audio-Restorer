"""Byte identity of the streamed sync paths against the whole-tape code they replaced (synthetic audio)."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

import modules.sync
from modules import stream_shift
from modules.ear import judge
from modules.utils import _save_audio_atomic

RATE = 44100


def _bytes(path):
    """The file's bytes with the PEAK chunk's timestamp zeroed: libsndfile stamps the write's wall-clock second there, so
    two writes of the same samples by the same code differ in those 4 bytes and nowhere else."""
    data = bytearray(Path(path).read_bytes())
    peak = data.find(b"PEAK")
    if peak >= 0:
        stamp, end = peak + 12, peak + 16
        data[stamp:end] = bytes(4)
    return bytes(data)


def _legacy_shift(processed_wav, output_wav, lag):
    """`sync._apply_shift_to_audio` as it was before streaming (HEAD c9a9a8ce)."""
    proc_audio, proc_sr = sf.read(str(processed_wav), always_2d=True)
    if proc_audio.shape[1] == 1:
        proc_audio = np.tile(proc_audio, (1, 2))
    shift_samples = -lag
    shifted = proc_audio
    if shift_samples != 0:
        shifted = np.roll(proc_audio, shift_samples, axis=0)
        if shift_samples > 0:
            shifted[:shift_samples] = 0
        else:
            shifted[shift_samples:] = 0
    assert _save_audio_atomic(output_wav, shifted, proc_sr, subtype="FLOAT")


def _source(path, frames, channels, subtype):
    rng = np.random.default_rng(frames + channels)
    sf.write(str(path), rng.uniform(-0.9, 0.9, (frames, channels)), RATE, subtype=subtype)
    return path


@pytest.mark.parametrize("subtype", ["FLOAT", "PCM_16", "PCM_24", "DOUBLE"])
@pytest.mark.parametrize("channels", [1, 2, 3])
@pytest.mark.parametrize("lag", [0, 1, -1, 777, -777, 4096, -4096, 5000, -5000, 13000, -13000, 20000, -20000])
def test_streamed_shift_writes_the_legacy_bytes(tmp_path, monkeypatch, subtype, channels, lag):
    """Every lag (inside a block, across blocks, past the whole file), every channel count and source subtype: the
    streamed file is the legacy file byte for byte."""
    monkeypatch.setattr(stream_shift, "BLOCK_FRAMES", 4096)
    src = _source(tmp_path / "p.wav", 13000, channels, subtype)
    _legacy_shift(src, tmp_path / "legacy.wav", lag)
    modules.sync._apply_shift_to_audio(src, tmp_path / "streamed.wav", lag)
    assert _bytes(tmp_path / "streamed.wav") == _bytes(tmp_path / "legacy.wav")


def test_streamed_shift_at_the_default_block(tmp_path):
    """Several default blocks long, a lag across a block edge."""
    src = _source(tmp_path / "p.wav", 3 * stream_shift.BLOCK_FRAMES + 17, 2, "FLOAT")
    lag = -(stream_shift.BLOCK_FRAMES + 5)
    _legacy_shift(src, tmp_path / "legacy.wav", lag)
    modules.sync._apply_shift_to_audio(src, tmp_path / "streamed.wav", lag)
    assert _bytes(tmp_path / "streamed.wav") == _bytes(tmp_path / "legacy.wav")


def test_layout_matches_the_roll():
    assert stream_shift.layout(10, 3) == (3, 0, 7, 0)
    assert stream_shift.layout(10, -3) == (0, 3, 7, 3)
    assert stream_shift.layout(10, 30) == (10, 0, 0, 0)
    assert stream_shift.layout(10, -30) == (0, 10, 0, 10)


def test_failed_shift_removes_the_temporary_file(tmp_path):
    out = tmp_path / "out.wav"
    assert not stream_shift.shift_file(tmp_path / "missing.wav", out, 0)
    assert not out.exists()
    assert not (tmp_path / "out.tmp.wav").exists()


def test_shift_failure_raises_alignment_error(tmp_path):
    with patch("modules.sync.stream_shift.shift_file", return_value=False):
        with pytest.raises(RuntimeError, match="Alignment Failed"):
            modules.sync._apply_shift_to_audio(tmp_path / "p.wav", tmp_path / "o.wav", 3)


def test_unaligned_copy_writes_the_legacy_bytes(tmp_path):
    src = _source(tmp_path / "p.wav", 9000, 1, "FLOAT")
    _legacy_shift(src, tmp_path / "legacy.wav", 0)
    modules.sync._copy_unaligned_audio(src, tmp_path / "copy.wav", "Sync: Skipped")
    assert _bytes(tmp_path / "copy.wav") == _bytes(tmp_path / "legacy.wav")


def _legacy_warp(processed_wav, output_wav, path, ref_len, proc_len, gpu=None):
    """`sync._warp_aligned_audio` as it was before (float64 read, float64 grids and CPU output)."""
    ref_indices, proc_indices = path[:, 0], path[:, 1]
    _, unique_idxs = np.unique(ref_indices, return_index=True)
    unique_idxs.sort()
    warp_func = modules.sync.interp1d(ref_indices[unique_idxs], proc_indices[unique_idxs], kind="linear", fill_value="extrapolate")
    audio, rate = sf.read(str(processed_wav), always_2d=True)
    frames = len(audio)
    indices = warp_func(np.linspace(0, ref_len - 1, frames))
    indices = modules.sync.scipy_signal.savgol_filter(indices, 51, 3)
    source_indices = indices * (frames / (proc_len - 1))
    if gpu is not None:
        _save_audio_atomic(output_wav, gpu(audio, source_indices), rate, subtype="FLOAT")
        return
    out = np.zeros_like(audio)
    for ch in range(audio.shape[1]):
        out[:, ch] = modules.sync.map_coordinates(audio[:, ch], [source_indices], order=3)
    _save_audio_atomic(output_wav, out, rate, subtype="FLOAT")


def _warp_path(ref_len, proc_len):
    ref = np.arange(ref_len)
    proc = np.minimum(proc_len - 1, np.round(ref * (proc_len - 1) / (ref_len - 1) + 1.5 * np.sin(ref / 7.0)).clip(0))
    return np.stack([ref, np.maximum.accumulate(proc)], axis=1).astype(np.int64)


def _torch_like_warp(audio, indices):
    """The GPU warp's arithmetic as the GPU sees it: the audio cast to float32 first."""
    return audio.astype(np.float32)[np.clip(np.round(indices).astype(np.int64), 0, len(audio) - 1)] * np.float32(0.5)


@pytest.mark.parametrize("subtype", ["FLOAT", "PCM_16", "PCM_24"])
@pytest.mark.parametrize("channels", [1, 2])
def test_cpu_warp_writes_the_legacy_bytes(tmp_path, subtype, channels):
    """The CPU warp on a float32 read and a float32 output writes the float64 version's bytes."""
    src = _source(tmp_path / "p.wav", 20000, channels, subtype)
    path = _warp_path(200, 210)
    with patch("modules.sync._apply_warp_gpu", return_value=None):
        _legacy_warp(src, tmp_path / "legacy.wav", path, 200, 210)
        modules.sync._warp_aligned_audio(src, tmp_path / "new.wav", path, 200, 210)
    assert _bytes(tmp_path / "new.wav") == _bytes(tmp_path / "legacy.wav")


def test_gpu_warp_input_is_unchanged(tmp_path):
    """The GPU warp receives the values it cast to float32 before, and the same indices."""
    src = _source(tmp_path / "p.wav", 20000, 2, "FLOAT")
    path = _warp_path(200, 190)
    _legacy_warp(src, tmp_path / "legacy.wav", path, 200, 190, gpu=_torch_like_warp)

    def _blocked(audio, index_blocks):
        return np.concatenate([_torch_like_warp(audio, indices) for _start, _stop, indices in index_blocks()])

    with (
        patch("modules.sync._cuda_ready", return_value=True),
        patch("modules.sync._apply_warp_gpu", side_effect=_blocked),
        patch("modules.sync.WARP_BLOCK", 4096),
    ):
        modules.sync._warp_aligned_audio(src, tmp_path / "new.wav", path, 200, 190)
    assert _bytes(tmp_path / "new.wav") == _bytes(tmp_path / "legacy.wav")


def test_read_for_warp_keeps_float64_for_integer_files(tmp_path):
    audio, _ = modules.sync._read_for_warp(_source(tmp_path / "p.wav", 100, 2, "PCM_24"))
    assert audio.dtype == np.float64
    audio, _ = modules.sync._read_for_warp(_source(tmp_path / "f.wav", 100, 2, "FLOAT"))
    assert audio.dtype == np.float32


@pytest.mark.parametrize("channels", [1, 2, 6])
@pytest.mark.parametrize("frames", [0, 1, 1023, 1024, 4097])
def test_streamed_mono_is_the_whole_file_mean(tmp_path, monkeypatch, channels, frames):
    monkeypatch.setattr(judge, "MONO_BLOCK_FRAMES", 1024)
    path = Path(tmp_path / "x.wav")
    sf.write(str(path), np.random.default_rng(3).uniform(-1, 1, (frames, channels)), 48000, subtype="FLOAT")
    whole, rate = sf.read(str(path), dtype="float32", always_2d=True)
    mono, mono_rate = judge._mono(path)
    assert mono_rate == rate == 48000
    assert mono.dtype == np.float32
    assert mono.tobytes() == whole.mean(axis=1).tobytes()


def test_a_failed_unaligned_copy_raises_rather_than_returning_a_missing_file(tmp_path):
    with patch("modules.sync.stream_shift.shift_file", return_value=False):
        with pytest.raises(RuntimeError, match="unaligned audio"):
            modules.sync._copy_unaligned_audio(tmp_path / "p.wav", tmp_path / "o.wav", "Sync: Skipped")
