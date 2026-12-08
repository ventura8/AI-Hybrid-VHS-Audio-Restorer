"""Hum evidence against a held note with a third partial (modules/hum_subtract.py, review round 9).

Round 8 took a square or sawtooth bass note on the mains fundamental as the tape's hum when it lasted the whole
20 s evidence window. Hum's level stays fixed while the programme moves; a note's follows its release and the
programme. The fundamental's persistence is now read over the whole span and must not follow the broadband level.
"""

import numpy as np
import pytest

from modules import hum_subtract

RATE = 16000


def _time(seconds):
    return np.arange(int(seconds * RATE)) / RATE


def _noise(seconds, seed=1):
    return 0.003 * np.random.default_rng(seed).standard_normal(int(seconds * RATE))


def _hum(seconds):
    clock = _time(seconds)
    return sum(0.003 * np.sin(2 * np.pi * 50.0 * k * clock + 0.3 * k) for k in (1, 2, 3))


def _square(hz, clock, level):
    return sum(level / k * np.sin(2 * np.pi * hz * k * clock) for k in (1, 3, 5, 7))


def _sawtooth(hz, clock, level):
    return sum(level / k * np.sin(2 * np.pi * hz * k * clock) for k in range(1, 7))


def _chords(clock, envelope):
    return envelope * sum(0.02 * np.sin(2 * np.pi * hz * clock) for hz in (523.3, 659.3, 784.0))


def _round8(monkeypatch):
    monkeypatch.setattr(hum_subtract, "PERSIST_MAX_S", hum_subtract.EVIDENCE_MAX_S)
    monkeypatch.setattr(hum_subtract, "follows_programme", lambda line, broadband: False)


def _held_square_released():
    """A square bass note on 50 Hz held 22 s (the whole evidence window), released while the programme goes on."""
    clock = _time(30.0)
    held = np.clip((22.0 - clock) / 0.3, 0.0, 1.0)
    return held * _square(50.0, clock, 0.02) + _chords(clock, 1.0) + _noise(30.0)


def _sawtooth_with_programme():
    """A sawtooth bass note on 50 Hz swelling with the chords it plays under, 4 s phrases."""
    clock = _time(30.0)
    swell = 0.75 + 0.25 * np.sin(2 * np.pi * clock / 4.0)
    return swell * _sawtooth(50.0, clock, 0.02) + _chords(clock, swell**4) + _noise(30.0)


@pytest.mark.parametrize("note", [_held_square_released, _sawtooth_with_programme])
def test_round8_took_the_note(monkeypatch, note):
    _round8(monkeypatch)
    assert hum_subtract.tape_evidence(note(), RATE, 50.0) is not None


@pytest.mark.parametrize("note", [_held_square_released, _sawtooth_with_programme])
def test_a_held_note_with_a_third_partial_is_not_evidence(note):
    assert hum_subtract.tape_evidence(note(), RATE, 50.0) is None


def test_hum_under_music_with_pauses_is_evidence():
    clock = _time(40.0)
    phrases = (np.sin(2 * np.pi * clock / 6.0) > -0.3) * (0.6 + 0.4 * np.sin(2 * np.pi * clock / 2.5)) ** 2
    bass = phrases * _sawtooth(55.0, clock, 0.02)
    reading = hum_subtract.tape_evidence(_hum(40.0) + bass + _chords(clock, phrases) + _noise(40.0), RATE, 50.0)
    assert reading is not None and reading[0] == pytest.approx(50.0, abs=0.01)


def test_hum_under_speech_over_a_long_span_is_evidence():
    clock = _time(60.0)
    speech = 0.05 * (np.sin(2 * np.pi * 0.4 * clock) > 0) * np.sin(2 * np.pi * 440.0 * clock) * (1 + (clock > 30.0))
    reading = hum_subtract.tape_evidence(_hum(60.0) + speech + _noise(60.0), RATE, 50.0)
    assert reading is not None and reading[0] == pytest.approx(50.0, abs=0.01)


def test_steady_hum_alone_is_evidence():
    assert hum_subtract.tape_evidence(_hum(30.0) + _noise(30.0, 5), RATE, 50.0) is not None


def test_follows_programme():
    broad = np.array([0.01, 0.04, 0.01, 0.04, 0.01])
    assert hum_subtract.follows_programme(broad * 0.5, broad)
    assert not hum_subtract.follows_programme(np.full(5, 0.003), broad)
    assert not hum_subtract.follows_programme(broad, np.full(5, 0.01))
