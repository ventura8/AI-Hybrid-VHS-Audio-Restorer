"""Review fix 8: a hard clip's rail-to-rail edge, cut short by the other rail, is not a ramp onto a pedestal, so a
DC-offset or half-rectified clip whose other rail sits at or over zero still reads clipped."""

import numpy as np
import pytest

from modules import declip_threshold


def _offset_clip(freq, lo, rate):
    n = np.arange(rate)
    signal = np.clip(0.45 + 1.5 * np.sin(2 * np.pi * freq * n / rate), lo, 0.9)
    return np.round(signal * 32767) / 32767


def _pedestals(rate, hold=16, base=0.0, level=0.5, count=5, run=200):
    ramp = int(100 * rate / 44100)
    parts = [np.full(500, base)]
    for _ in range(count):
        parts += [np.linspace(base, level, ramp), np.full(run, level), np.linspace(level, base, ramp), np.full(hold, base)]
    return np.concatenate(parts).astype(np.float32)


@pytest.mark.parametrize("rate", [44100, 96000])
@pytest.mark.parametrize("lo", [0.0, 0.05])
def test_offset_clip_with_other_rail_over_zero_reads_clipped(rate, lo):
    assert declip_threshold.plateau_clipped(_offset_clip(1000, lo, rate), rate)


@pytest.mark.parametrize("rate", [44100, 96000])
@pytest.mark.parametrize("freq,lo,expected", [(200, 0.0, False), (200, 0.05, False), (1000, -0.9, True), (200, -0.9, True)])
def test_other_offset_clips_keep_their_verdict(rate, freq, lo, expected):
    assert declip_threshold.plateau_clipped(_offset_clip(freq, lo, rate), rate) is expected


def test_pedestal_and_clip_at_96k():
    assert not declip_threshold.polarity_clipped(_pedestals(96000), 96000)
    assert declip_threshold.plateau_clipped(_offset_clip(1000, 0.0, 96000), 96000)


def test_a_cut_short_arrival_needs_the_full_hold():
    assert declip_threshold._hold_length(np.array([-0.2, -0.2, -0.05]), 0.9, 1e-6, 44100) == 64
    assert declip_threshold._hold_length(np.array([-0.2, -0.2, -0.2]), 0.9, 1e-6, 44100) == declip_threshold.SHORT_HOLD


def test_a_stretch_too_short_for_the_hold_does_not_settle():
    assert not declip_threshold._holds_level(np.zeros(3), 1e-6, 4)
    assert declip_threshold._holds_level(np.zeros(4), 1e-6, 4)
