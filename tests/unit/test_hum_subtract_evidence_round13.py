"""Hum evidence, review round 13 (modules/hum_subtract.py).

Round 12 anchored the blocks on the span's fundamental: a note 0.25-1.5 Hz off the hum with a second partial, held
in the middle block only, took the anchor, and every other block missed the 50 Hz hum within `BLOCK_DRIFT_HZ`, so
real hum was refused. The anchor is now the blocks' consensus. Round 12 also measured a line against the whole
block's median power, which a decaying bass line fills: hum 15-20 dB over the noise stood only 4-6 dB over it. A
line now also stands against a low percentile of its bin over the block's quiet frames.
"""

import numpy as np
import pytest

from modules import hum_subtract

RATE = 16000
CLOCK = np.arange(int(120.0 * RATE)) / RATE
NOISE = 0.003 * np.random.default_rng(3).standard_normal(len(CLOCK))
BASS_NOTES = (55.0, 65.4, 73.4, 82.4, 98.0, 110.0, 49.0)


def _hum(amplitude):
    return sum(amplitude / np.sqrt(k) * np.sin(2 * np.pi * 50.0 * k * CLOCK) for k in (1, 2, 3))


def _verdict(audio, hz=50.0):
    return hum_subtract.persists(audio, RATE, hz)


def _bass_line():
    out = np.zeros(len(CLOCK))
    for start in range(0, 120, 2):
        held = (CLOCK >= start) & (CLOCK < start + 2)
        since = CLOCK[held] - start
        envelope = np.minimum(since / 0.02, 1) * np.exp(-since) * np.minimum((2 - since) / 0.02, 1)
        note = BASS_NOTES[start // 2 % len(BASS_NOTES)]
        out[held] += sum(0.03 / k * np.sin(2 * np.pi * note * k * CLOCK[held]) for k in range(1, 6)) * envelope
    return out


@pytest.mark.parametrize("note_hz", [50.25, 50.4, 49.7])
def test_a_note_held_in_the_middle_block_does_not_take_the_anchor(note_hz):
    middle = (CLOCK >= 60.0) & (CLOCK < 90.0)
    note = 0.01 * np.sin(2 * np.pi * note_hz * CLOCK) + 0.005 * np.sin(2 * np.pi * 2 * note_hz * CLOCK)
    audio = _hum(0.001) + NOISE + middle * note
    start, stop = 65 * RATE, 85 * RATE
    window = audio[start:stop]
    span_f0 = hum_subtract.peak_f0(window, RATE, 50.0, np.arange(1.0, 5.0))
    assert span_f0 == pytest.approx(note_hz, abs=0.02)
    assert _verdict(audio, span_f0)


@pytest.mark.parametrize("over_noise_db", [15.0, 20.0])
def test_hum_under_a_decaying_bass_line_is_accepted(over_noise_db):
    amplitude = 0.003 * np.sqrt(2.0 / RATE) * 10.0 ** (over_noise_db / 20.0) * np.sqrt(1.5)
    assert _verdict(_hum(amplitude) + NOISE + _bass_line())


def test_a_bass_line_without_hum_is_refused():
    assert not _verdict(NOISE + _bass_line())


def test_the_consensus_is_the_median_of_the_blocks_own_fundamentals():
    candidates = np.array([49.9, 50.0, 50.25])
    tables = [(candidates, np.array([-np.inf, 1.0, -np.inf]))] * 2 + [(candidates, np.array([-np.inf, 1.0, 9.0]))]
    assert hum_subtract.consensus_f0(tables, 50.25) == (50.25, 50.0)
    assert hum_subtract.consensus_f0([(candidates, np.full(3, -np.inf))], 50.0) == (50.0, None)


def test_a_short_block_has_no_quiet_frames():
    assert hum_subtract.quiet_power(NOISE[: 8 * RATE], RATE, np.array([50.0]), np.array([1.0])) is None
