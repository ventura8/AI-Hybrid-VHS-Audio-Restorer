"""Review fix 7: the pedestal rule's hold is noise-aware and timed in seconds, short holds reached by a ramp settle, a
settled level under zero is the other polarity (a clip), and a coarse quantiser's staircase is the clip's slope."""

import numpy as np
import pytest

from modules import declip_threshold

RATE = 44100


def _pedestals(hold, base, dither=0.0, level=0.5, ramp=100, count=5, run=200):
    parts = [np.full(500, base)]
    for _ in range(count):
        parts += [np.linspace(base, level, ramp), np.full(run, level), np.linspace(level, base, ramp), np.full(hold, base)]
    signal = np.concatenate(parts)
    noise = np.random.default_rng(0).normal(0.0, dither, len(signal)) if dither else 0.0
    return (signal + np.where(np.abs(signal - level) > 1e-9, noise, 0.0)).astype(np.float32)


def _quantise(signal, bits):
    full = 2 ** (bits - 1) - 1
    return (np.round(signal * full) / full).astype(np.float32)


def _wave(freq, dc, amp, rate, rail=0.9):
    n = np.arange(int(rate * max(2.0, 4.0 / freq)))
    return np.clip(dc + amp * np.sin(2 * np.pi * freq * n / rate), -1.0, rail)


@pytest.mark.parametrize("hold", [8, 16, 32, 48])
@pytest.mark.parametrize("base", [0.0, 0.2])
def test_short_holds_between_pedestals_are_not_a_clip(hold, base):
    assert not declip_threshold.polarity_clipped(_pedestals(hold, base))


@pytest.mark.parametrize("dither", [1e-6, 3e-5, 1e-4])
@pytest.mark.parametrize("base", [0.0, 0.2])
def test_a_dithered_mute_level_is_still_a_pedestal(dither, base):
    assert not declip_threshold.polarity_clipped(_pedestals(2000, base, dither=dither))


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
@pytest.mark.parametrize("bits", [16, 12, 8])
@pytest.mark.parametrize("freq", [2, 5, 10])
def test_coarse_low_frequency_dc_offset_clip_reads_clipped(rate, bits, freq):
    signal = _quantise(_wave(freq, 0.35, 0.65, rate), bits)
    assert declip_threshold.plateau_clipped(signal, rate)


@pytest.mark.parametrize("rate", [44100, 96000])
@pytest.mark.parametrize("bits", [16, 12, 8])
@pytest.mark.parametrize("freq,dc", [(2, 0.0), (5, 0.35), (40, 0.0)])
def test_unclipped_coarse_low_frequency_tone_is_not_a_clip(rate, bits, freq, dc):
    signal = _quantise(_wave(freq, dc, 0.5, rate, rail=1.0), bits)
    assert not declip_threshold.plateau_clipped(signal, rate)


def test_the_hold_is_timed_in_seconds():
    assert declip_threshold._hold_length(np.zeros(3), 0.5, 1e-6, 44100) == 64
    assert declip_threshold._hold_length(np.zeros(3), 0.5, 1e-6, 96000) == 139
    assert declip_threshold._hold_length(np.zeros(3), 0.5, 1e-6, None) == 64
    assert declip_threshold._hold_length(np.full(3, -0.01), 0.5, 1e-6, 96000) == declip_threshold.SHORT_HOLD


def test_a_held_level_under_zero_does_not_settle():
    values = np.concatenate([np.linspace(0.5, -0.1, 10), np.full(200, -0.1)])
    assert not declip_threshold._settles(values, 0, 1, 0.5, RATE)
    assert declip_threshold._settles(values + 0.2, 0, 1, 0.5, RATE)


def test_a_staircase_step_leaving_downwards_does_not_settle():
    values = np.concatenate([np.linspace(0.5, 0.3, 10), np.full(200, 0.3), [0.29]])
    assert not declip_threshold._settles(values, 0, 1, 0.5, RATE)


def test_hold_tolerance_is_capped():
    assert declip_threshold._hold_tolerance(np.zeros(0), 0.5) == pytest.approx(5e-7)
    assert declip_threshold._hold_tolerance(np.array([1.0, -1.0, 1.0]), 0.5) == declip_threshold.NOISE_CAP
