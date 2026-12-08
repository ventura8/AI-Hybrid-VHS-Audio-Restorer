"""Hum evidence, review round 11 (modules/hum_subtract.py).

Round 10 read the persistence over the whole span at the one fundamental measured on its middle 20 s, so a tape's
speed drift moved the hum off it far from the middle and real hum was refused, and the broadband level's mains guard
missed the drifted upper harmonics of a buzz. Each block now reads its own fundamental (`block_f0`).
"""

import numpy as np
import pytest
import soundfile as sf

from modules import defect_span_apply, hum_subtract

RATE = 16000


def _time(seconds):
    return np.arange(int(seconds * RATE)) / RATE


def _noise(seconds, seed=1):
    return 0.003 * np.random.default_rng(seed).standard_normal(int(seconds * RATE))


def _span_reading(tmp_path, audio):
    path = tmp_path / "span.wav"
    sf.write(path, audio, RATE, subtype="FLOAT")
    span = defect_span_apply.Span(0, len(audio), (0,), meta={"mains_hz": 50.0})
    with sf.SoundFile(str(path)) as source:
        return hum_subtract._span_evidence(source, span, None).get(0)


def _drifting(seconds, drift_hz, harmonics, level=None):
    """Hum whose fundamental moves linearly by `drift_hz` over the span, centred on 50 Hz."""
    clock = _time(seconds)
    phase = 2 * np.pi * np.cumsum(50.0 + drift_hz * (clock / seconds - 0.5)) / RATE
    gain = 1.0 if level is None else level(clock)
    return gain * sum(0.003 / np.sqrt(k) * np.sin(k * phase + 0.3 * k) for k in harmonics)


def test_ten_minutes_of_hum_drifting_one_and_a_half_percent_is_evidence(tmp_path):
    reading = _span_reading(tmp_path, _drifting(600.0, 1.5, (1, 2, 3)) + _noise(600.0))
    assert reading is not None and reading[0] == pytest.approx(50.0, abs=0.05)


def test_hum_drifting_to_the_tracking_limit_is_evidence(tmp_path):
    """3 % end to end (1.5 Hz either side of the middle): round 10 read the far frames 8-13 dB low and refused it."""
    reading = _span_reading(tmp_path, _drifting(600.0, 3.0, (1, 2, 3)) + _noise(600.0))
    assert reading is not None and reading[0] == pytest.approx(50.0, abs=0.05)


def test_a_drifting_buzz_whose_level_wanders_is_evidence(tmp_path):
    def wander(clock):
        return 10.0 ** (4.0 * np.sin(2 * np.pi * clock / 40.0) / 20.0)

    audio = _drifting(120.0, 0.2, range(1, 121), wander) + 0.1 * _noise(120.0)
    assert _span_reading(tmp_path, audio) is not None


def test_block_f0_follows_the_drift():
    clock = _time(30.0)
    audio = sum(0.003 * np.sin(2 * np.pi * 50.6 * k * clock) for k in (1, 2, 3)) + _noise(30.0)
    assert hum_subtract.block_f0(audio, RATE, 50.0) == pytest.approx(50.6, abs=0.02)


def test_the_late_release_is_still_refused(tmp_path):
    clock = _time(60.0)
    held = np.clip((50.0 - clock) / 0.3, 0.0, 1.0)
    square = sum(0.02 / k * np.sin(2 * np.pi * 50.0 * k * clock) for k in (1, 3, 5, 7))
    chords = sum(0.02 * np.sin(2 * np.pi * hz * clock) for hz in (523.3, 659.3, 784.0))
    assert _span_reading(tmp_path, held * square + chords + _noise(60.0)) is None
