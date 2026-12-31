"""`cathar_declip_confined` against the whole-file declip with the real cathar (skipped where none is installed):
the declip stage's output equal in float32, sample for sample, on short synthetic stereo files."""

import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from modules import cathar, cathar_declip_confined, cathar_declip_split, config, utils

RATE = 48000
THRESHOLD = 0.95


def _binary():
    found = os.environ.get("AI_RESTORE_CATHAR_BIN") or shutil.which(utils.CATHAR_BIN)
    return found if found and Path(found).is_file() else None


BINARY = _binary()
pytestmark = pytest.mark.skipif(BINARY is None, reason="cathar is not installed")


def _programme(seconds, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    left = 0.45 * np.sin(2 * np.pi * 220.0 * t) + 0.05 * rng.standard_normal(t.size)
    right = 0.4 * np.sin(2 * np.pi * 331.0 * t + 0.3) + 0.05 * rng.standard_normal(t.size)
    return np.stack([left, right], axis=1)


def _clip_burst(audio, start_s, length_s, channels=(0, 1)):
    lo, hi = int(start_s * RATE), int((start_s + length_s) * RATE)
    for channel in channels:
        audio[lo:hi, channel] = np.clip(audio[lo:hi, channel] * 2.6, -0.97, 0.97)


def _render(monkeypatch, tmp_path, audio, confined):
    monkeypatch.setattr(cathar, "CATHAR_DECLIP_CONFINED", confined)
    monkeypatch.setattr(config, "CATHAR_DECLIP_METHOD", "spade")
    folder = tmp_path / ("confined" if confined else "whole")
    folder.mkdir()
    source = folder / "source.wav"
    sf.write(str(source), audio.astype(np.float32), RATE, subtype="FLOAT")
    output = cathar._cathar_declip_step(source, folder, threshold=THRESHOLD)
    return sf.read(str(output), dtype="float32", always_2d=True)[0]


@pytest.fixture(name="declip")
def _declip(monkeypatch, tmp_path):
    monkeypatch.setattr(cathar, "CATHAR_BIN", BINARY)
    monkeypatch.setattr(cathar_declip_split, "CATHAR_BIN", BINARY)
    monkeypatch.setattr(cathar, "CATHAR_DECLIP_MODE", "always")
    monkeypatch.setattr(cathar, "CATHAR_DECLIP_CHUNKED", False)
    chunks = []
    real_run = cathar_declip_confined.run
    monkeypatch.setattr(cathar_declip_confined, "run", lambda *args: chunks.append(real_run(*args)) or chunks[-1])

    def both(audio):
        whole = _render(monkeypatch, tmp_path, audio, False)
        confined = _render(monkeypatch, tmp_path, audio, True)
        return whole, confined, chunks[-1]

    return both


def test_no_clip_passes_the_input_through(declip):
    audio = _programme(3.0, 1).astype(np.float32)
    whole, confined, chunks = declip(audio)
    assert chunks == []
    assert np.array_equal(whole, audio)
    assert np.array_equal(confined, whole)


def test_sparse_clips_at_off_grid_offsets(declip):
    audio = _programme(8.0, 2)
    _clip_burst(audio, 1.7371, 0.0213)
    _clip_burst(audio, 5.9013, 0.0117, channels=(1,))
    whole, confined, chunks = declip(audio)
    assert len(chunks) == 2
    assert not np.array_equal(whole, audio.astype(np.float32))
    assert np.array_equal(confined, whole)


def test_clips_within_a_second_of_the_file_edges(declip):
    audio = _programme(4.0, 3)
    _clip_burst(audio, 0.3001, 0.015)
    _clip_burst(audio, 3.6123, 0.02, channels=(0,))
    whole, confined, chunks = declip(audio)
    assert chunks[0][0] == 0
    assert chunks[-1][1] == audio.shape[0]
    assert np.array_equal(confined, whole)


def test_dense_clipping_with_no_safe_cut(declip):
    audio = _programme(3.0, 4)
    for start in np.arange(0.05, 2.95, 0.4):
        _clip_burst(audio, float(start), 0.01)
    whole, confined, chunks = declip(audio)
    assert chunks == [(0, audio.shape[0])]
    assert np.array_equal(confined, whole)
