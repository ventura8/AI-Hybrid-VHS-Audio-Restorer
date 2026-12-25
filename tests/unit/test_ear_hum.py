"""Edge paths of the ear's hum and rumble readings (`modules/ear/hum.py`)."""

from types import SimpleNamespace

import numpy as np

from modules.ear import hum, levels

RATE = 16000


def _noise(seconds, seed=0, rate=RATE):
    """Deterministic white noise."""
    return np.random.default_rng(seed).standard_normal(int(seconds * rate)).astype(np.float64) * 0.1


def _patch_io(monkeypatch, source, restored):
    """Serves the two signals in place of the files and skips the alignment."""
    signals = {"src": source, "rst": restored}
    monkeypatch.setattr(hum, "_mono", lambda path: (signals[path], RATE))
    monkeypatch.setattr(hum.pair_alignment, "align", lambda a, b, _rate: (a, b, SimpleNamespace(lag=0)))


def test_harmonics_past_nyquist_stop_the_sum():
    """At a low rate the harmonic series ends at the Nyquist frequency."""
    assert hum.hum_line_level_db(_noise(30, rate=800), 800, 60.0) is not None


def test_low_band_deviation_refuses_short_or_silent_audio():
    """Too few frames, or frames whose level cannot be ranked, read nothing."""
    short = _noise(0.5)
    assert hum._low_band_deviation_db(short, short, RATE, 50.0) is None
    blank = np.full(RATE * 4, np.nan)
    assert hum._low_band_deviation_db(blank, blank, RATE, 50.0) is None


def test_rumble_reads_a_level_and_refuses_short_audio():
    """The quiet frames' low band gives a finite level; a short clip gives none."""
    assert np.isfinite(hum._rumble_db(_noise(2), RATE))
    assert hum._rumble_db(_noise(0.1), RATE) is None


def test_rumble_is_limited_to_the_quietest_fifth():
    """With 100 distinct frame levels, the last 80 frames must not affect rumble."""
    frames = np.repeat(np.arange(1, 101, dtype=float), levels.FRAME)
    raised = frames.copy()
    boundary = 20 * levels.FRAME
    raised[boundary:] += 100
    assert hum._rumble_db(frames, RATE) == hum._rumble_db(raised, RATE)


def test_unrelated_audio_cannot_receive_a_paired_score(monkeypatch):
    """GCC abstains on independent noise, even when both clips are long enough to score."""
    monkeypatch.setenv(hum.pair_alignment.METHOD_ENV, hum.pair_alignment.ALIGN_GCC)
    signals = {"src": _noise(6), "rst": _noise(6, seed=2)}
    monkeypatch.setattr(hum, "_mono", lambda path: (signals[path], RATE))
    assert hum.measure("src", "rst", 50.0) is None


def test_gain_match_refuses_short_or_unrankable_audio():
    """Too few frames, or no loud frame to match on, give no gain."""
    assert hum._gain_matched(_noise(0.1), _noise(0.1)) is None
    blank = np.full(RATE, np.nan)
    assert hum._gain_matched(blank, blank) is None


def test_measure_returns_none_on_short_audio(monkeypatch):
    """A clip too short to gain-match yields no row."""
    _patch_io(monkeypatch, _noise(0.1), _noise(0.1, seed=1))
    assert hum.measure("src", "rst", 50.0) is None


def test_measure_returns_none_when_a_reading_is_missing(monkeypatch):
    """A missing deviation reading yields no row."""
    _patch_io(monkeypatch, _noise(3), _noise(3, seed=1))
    monkeypatch.setattr(hum, "_low_band_deviation_db", lambda *_args: None)
    assert hum.measure("src", "rst", 50.0) is None


def test_measure_rumble_row_has_no_line_drop(monkeypatch):
    """The rumble reading leaves out the mains line drop."""
    _patch_io(monkeypatch, _noise(3), _noise(3, seed=1))
    row = hum.measure("src", "rst", 50.0, band="rumble")
    assert row is not None
    assert "hum_line_drop_db" not in row
