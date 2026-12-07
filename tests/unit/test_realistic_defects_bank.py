"""The noise bank, the codec pass and the short-input edges of `scripts/realistic_defects.py`."""

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts import realistic_defects as defects

RATE = defects.TARGET_RATE


def _noise(seconds, level=0.01, seed=0):
    """Steady Gaussian noise, which the bank reads as tape noise."""
    return (np.random.default_rng(seed).normal(0.0, level, int(seconds * RATE))).astype(np.float32)


def _tone(seconds, level=0.5):
    """A loud sine, which is no tape noise."""
    return (level * np.sin(2.0 * np.pi * 440.0 * np.arange(int(seconds * RATE)) / RATE)).astype(np.float32)


def test_stationary_noise_needs_four_frames():
    """A window under four frames is never noise."""
    assert defects._is_stationary_noise(_noise(0.01)) is False


def test_quietest_window_finds_the_noise():
    """The quietest stationary window is the noise after the tone."""
    mono = np.concatenate([_tone(1.0), _noise(1.0)])
    window = int(0.5 * RATE)
    found = defects._quietest_window(mono, window)
    assert len(found) == window
    assert float(np.max(np.abs(found))) < 0.1


def test_quietest_window_none_and_short():
    """A tone has no noise window; a recording no longer than the window is judged whole."""
    assert defects._quietest_window(_tone(1.0), int(0.25 * RATE)) is None
    short = _noise(0.2)
    assert defects._quietest_window(short, len(short)) is short
    assert defects._quietest_window(_tone(0.2), int(0.25 * RATE)) is None


def _writer(samples):
    """A `subprocess.run` stand-in that writes `samples` to the command's last path."""

    def run(command, **_kwargs):
        target = Path(command[-1])
        if target.suffix == ".wav":
            sf.write(str(target), samples, RATE, subtype="FLOAT")
        else:
            target.write_bytes(b"coded")

    return run


def test_extract_mono_reads_the_decode(tmp_path, monkeypatch):
    """The decoded stereo is averaged to mono."""
    monkeypatch.setattr(defects.subprocess, "run", _writer(np.full((10, 2), 0.25, dtype=np.float32)))
    mono = defects._extract_mono(tmp_path / "c.mkv", tmp_path / "c.wav")
    assert np.allclose(mono, 0.25)


def test_extract_mono_timeout_and_missing(tmp_path, monkeypatch):
    """A stalled or failed decode loses only that capture."""

    def stall(command, **_kwargs):
        raise subprocess.TimeoutExpired(command, 120)

    monkeypatch.setattr(defects.subprocess, "run", stall)
    assert defects._extract_mono(tmp_path / "c.mkv", tmp_path / "c.wav") is None
    monkeypatch.setattr(defects.subprocess, "run", lambda *_args, **_kwargs: None)
    assert defects._extract_mono(tmp_path / "c.mkv", tmp_path / "d.wav") is None


def _corpus(tmp_path, monkeypatch):
    """A corpus of six clips whose decodes are stubbed: none, short, tonal and three noise captures."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    captures = {"none": None, "short": _noise(0.1), "tone": _tone(1.0), "a": _noise(1.0, seed=1), "b": _noise(1.0, seed=2)}
    captures["c"] = _noise(1.0, seed=3)
    for name in captures:
        (corpus / f"{name}.mkv").write_bytes(b"")

    def extract(clip, probe):
        probe.write_bytes(b"x")
        return captures[Path(clip).stem]

    monkeypatch.setattr(defects, "_extract_mono", extract)
    return corpus, [{"file": f"{name}.mkv"} for name in captures] + [{"file": "gone.mkv"}]


def test_build_noise_bank_skips_what_it_cannot_use(tmp_path, monkeypatch):
    """Missing clips, failed decodes, short and tonal captures are skipped; the bank holds the rest."""
    corpus, catalog = _corpus(tmp_path, monkeypatch)
    bank = defects.build_noise_bank(corpus, catalog, tmp_path / "work", count=8, seconds=0.5)
    assert [len(window) for window in bank] == [int(0.5 * RATE)] * 3
    assert not list((tmp_path / "work").glob("probe_*.wav"))


def test_build_noise_bank_stops_at_count(tmp_path, monkeypatch):
    """The bank stops once it holds `count` windows."""
    corpus, catalog = _corpus(tmp_path, monkeypatch)
    assert len(defects.build_noise_bank(corpus, catalog, tmp_path / "work", count=1, seconds=0.5)) == 1


def test_inject_codec_pads_a_short_decode(tmp_path, monkeypatch):
    """A decode shorter than the input is padded to its length."""
    monkeypatch.setattr(defects.subprocess, "run", _writer(np.full((5, 1), 0.5, dtype=np.float32)))
    out = defects.inject_codec(np.ones(8, dtype=np.float32), RATE, tmp_path)
    assert out.shape == (8,)
    assert np.allclose(out[:5], 0.5)
    assert np.allclose(out[5:], 0.0)


def test_inject_codec_keeps_the_input_on_failure(tmp_path, monkeypatch):
    """A stalled or failed coder leaves the programme as it was."""
    mono = np.linspace(0.0, 1.0, 8)

    def stall(command, **_kwargs):
        raise subprocess.TimeoutExpired(command, 120)

    monkeypatch.setattr(defects.subprocess, "run", stall)
    assert np.allclose(defects.inject_codec(mono, RATE, tmp_path / "a"), mono)
    monkeypatch.setattr(defects.subprocess, "run", lambda *_args, **_kwargs: None)
    assert np.allclose(defects.inject_codec(mono, RATE, tmp_path / "b"), mono)


def test_ghost_tiles_a_short_recording():
    """A ghost shorter than the programme is repeated to its length."""
    out = defects.inject_ghost_recording(_noise(0.5), RATE, _noise(0.1, seed=4))
    assert out.shape == (int(0.5 * RATE),)


def test_short_programme_takes_no_dropout_or_burst():
    """A programme too short for a dropout or a burst is returned unchanged."""
    mono = _noise(0.05)
    rng = np.random.default_rng(0)
    assert np.allclose(defects.inject_dropouts(mono, RATE, rng), mono)
    out = defects._bursts(mono, RATE, rng, (2, 3), (100.0, 200.0), (500.0, 2000.0), -6.0)
    assert np.allclose(out, mono)
