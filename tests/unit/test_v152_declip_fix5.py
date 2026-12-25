"""Review fix 5 of the clipping reads: plateaus split across blocks, and held DC levels read as rails."""

import numpy as np
import pytest
import soundfile as sf

from modules import analog_clip, declip_threshold

RATE = 48000
BLOCK = 4096


def _seam_signal(length, offset):
    """Seven plateaus of `length` samples at 0.5 on smooth crests, each starting `offset` samples before a block end."""
    signal = np.zeros(BLOCK * 8, np.float32)
    for k in range(1, 8):
        start = k * BLOCK - offset
        middle = start + length // 2
        crest, crest_end, stop = middle - 30, middle + 30, start + length
        signal[crest:crest_end] = 0.5 * np.sin(np.linspace(0.2, np.pi - 0.2, 60))
        signal[start:stop] = 0.5
    return signal


@pytest.mark.parametrize("length,offset", [(3, 1), (3, 2), (4, 2), (4, 1), (4, 3), (5, 2), (6, 5), (3, 0), (3, 3)])
def test_split_plateaus_read_as_one_block(tmp_path, length, offset):
    path = tmp_path / "seam.wav"
    sf.write(path, _seam_signal(length, offset), RATE, subtype="FLOAT")
    whole = declip_threshold.measured_plateaus(path, block=BLOCK * 16)
    assert declip_threshold.measured_plateaus(path, block=BLOCK) == whole
    assert declip_threshold.measured_plateaus(path, block=7) == whole
    assert whole[0][0][1] == [0.5] * 7


def _holds(level, ramp, hold=2900, count=5, spacing=15000):
    signal = np.zeros(RATE * 2)
    for k in range(count):
        start = k * spacing + 1000
        top, fall, end = start + ramp, start + ramp + hold, start + 2 * ramp + hold
        signal[start:top] = np.linspace(0, level, ramp)
        signal[top:fall] = level
        signal[fall:end] = np.linspace(level, 0, ramp)
    return signal


def _noisy(signal):
    return signal + 1e-4 * np.random.default_rng(0).standard_normal(len(signal))


def test_slow_fade_hold_is_not_a_plateau():
    """A 2000-sample fade into a hold at 0.9: the exact read refuses it (the histogram read still piles at it)."""
    signal = _holds(0.9, 2000)
    assert not declip_threshold.plateau_clipped(signal)
    assert declip_threshold.array_plateaus(signal)[0] == ([], [])


@pytest.mark.parametrize("level,ramp", [(0.5, 100), (0.5, 10), (0.3, 480), (-0.5, 100)])
def test_dc_hold_is_not_a_rail(level, ramp):
    signal = _holds(level, ramp)
    assert not declip_threshold.plateau_clipped(signal)
    assert declip_threshold.array_plateaus(signal)[0] == ([], [])
    assert analog_clip.analog_clipped(_noisy(signal), RATE) is not True


def test_mute_pedestal_is_not_a_rail():
    """A muted stretch held at a DC pedestal between digital silence, stepped into and out of."""
    signal = _holds(0.3, 1, hold=12000, count=4, spacing=23000)
    assert not declip_threshold.plateau_clipped(signal)
    assert analog_clip.analog_clipped(_noisy(signal), RATE) is not True


def test_lineup_tone_level_is_not_a_rail():
    t = np.arange(RATE * 4) / RATE
    tone = 0.5 * np.sin(2 * np.pi * 1000 * t) * np.clip(t / 0.05, 0, 1)
    assert not declip_threshold.plateau_clipped(tone)
    assert analog_clip.analog_clipped(_noisy(tone), RATE) is not True


def test_clipped_programme_still_fires():
    t = np.arange(RATE * 4) / RATE
    clipped = np.clip(0.6 * np.sin(2 * np.pi * 50 * t), -0.3, 0.3)
    assert declip_threshold.plateau_clipped(clipped)
    assert len(declip_threshold.array_plateaus(clipped)[0][0]) >= declip_threshold.MIN_RUNS


def test_still_frames_marks_held_levels():
    frame = 1024
    values = np.concatenate((np.full(frame, 0.5), np.sin(np.arange(frame))))
    assert analog_clip.still_frames(values, frame, 2).tolist() == [True, False]


def test_settles_needs_a_held_level():
    values = np.array([0.5, 0.4, 0.3, 0.2, 0.1])
    assert not declip_threshold._settles(values, 0, 1, 0.5)
