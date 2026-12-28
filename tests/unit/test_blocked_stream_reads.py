"""The blocked reads give the whole-read samples: the two-pass piece copies and the DTW feature load."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from modules import dtw_load, two_pass

SMALL = 1000


def _write(path, frames, rate=44100, channels=2, seed=0):
    """Noise written to `path` as float WAV; returns the samples."""
    data = (np.random.default_rng(seed).standard_normal((frames, channels)) * 0.3).astype(np.float32)
    sf.write(str(path), data, rate, subtype="FLOAT")
    return data


def _scene(start, stop):
    """A scene spanning `[start, stop)`."""
    return SimpleNamespace(start=start, stop=stop)


def test_write_group_source_copies_the_pieces_across_block_edges(tmp_path, monkeypatch):
    """Pieces longer than a block come out sample for sample."""
    data = _write(tmp_path / "o.wav", 9000)
    monkeypatch.setattr(two_pass, "BLOCK", SMALL)
    group = SimpleNamespace(scenes=[_scene(100, 3100), _scene(5000, 8999)])
    path = two_pass.write_group_source(tmp_path / "o.wav", group, tmp_path, 7)
    got = sf.read(str(path), dtype="float32", always_2d=True)[0]
    want = np.concatenate([data[lo:hi] for lo, hi, _ in group.pieces])
    assert np.array_equal(got, want)
    assert any(hi - lo > SMALL for lo, hi, _ in group.pieces)


@pytest.mark.parametrize("pieces", [[(0, 3500, 0)], [(10, 2600, 0), (5000, 9000, 2590)], [(7000, 8000, 0)]])
def test_cut_incumbent_matches_the_whole_read_across_block_edges(tmp_path, monkeypatch, pieces):
    """The blocked cut equals the cut read in one go, the zero padding past the render's end included."""
    _write(tmp_path / "r.wav", 8000, rate=88200)
    group = SimpleNamespace(pieces=pieces)
    whole = sf.read(str(two_pass.cut_incumbent(tmp_path / "r.wav", group, tmp_path / "w.wav", 44100)), dtype="float32")[0]
    monkeypatch.setattr(two_pass, "BLOCK", SMALL)
    got = sf.read(str(two_pass.cut_incumbent(tmp_path / "r.wav", group, tmp_path / "b.wav", 44100)), dtype="float32")[0]
    assert len(got) > SMALL
    assert np.array_equal(got, whole)


@pytest.mark.parametrize(
    ("rate", "channels", "frames"),
    [(44100, 2, 3 * dtw_load.BLOCK + 17), (48000, 1, 2 * dtw_load.BLOCK), (8192, 2, dtw_load.BLOCK + 3), (22050, 6, 5000)],
)
def test_load_mono_matches_librosa_load(tmp_path, rate, channels, frames):
    """The blocked load equals librosa's whole load bit for bit, resampled or not, any channel count."""
    _write(tmp_path / "a.wav", frames, rate, channels, seed=rate)
    librosa = pytest.importorskip("librosa")
    want = librosa.load(str(tmp_path / "a.wav"), sr=8192, mono=True)[0]
    got = dtw_load.load_mono(tmp_path / "a.wav", 8192)
    assert got.dtype == want.dtype
    assert got.shape == want.shape
    assert np.array_equal(got, want)


def test_fix_length_pads_a_short_stream():
    """A stream shorter than librosa's length is zero-padded."""
    assert np.array_equal(dtw_load.fix_length(np.ones(2, np.float32), 4), [1, 1, 0, 0])


class _FakeStream:
    """soxr.ResampleStream stand-in: keeps every 4th sample, flushes nothing."""

    def __init__(self, native, rate, channels, dtype, quality):
        self.args = (native, rate, channels, dtype, quality)

    def resample_chunk(self, chunk, last=False):
        return np.asarray(chunk, np.float32)[::4] if not last else np.zeros(0, np.float32)


def test_load_mono_resamples_through_a_soxr_stream_and_fixes_the_length(tmp_path):
    """Without soxr installed (CI has no ml group) the resampling path still runs and lands on librosa's length."""
    _write(tmp_path / "a.wav", 4001, 32768, 2, seed=3)
    fake = SimpleNamespace(ResampleStream=_FakeStream)
    with patch.dict("sys.modules", {"soxr": fake}):
        got = dtw_load.load_mono(tmp_path / "a.wav", 8192)
    assert got.dtype == np.float32
    assert len(got) == 1001
