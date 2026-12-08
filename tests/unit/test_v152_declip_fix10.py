"""Review fix 10: a sample-rate-locked clip whose edge lands exactly on its other rail reads clipped (A), and an
8-bit staircase fade is a pedestal (B), clean and under hiss with fixed seeds."""

import numpy as np
import pytest

from modules import declip_threshold


def _quantise(signal, bits=16):
    scale = 2 ** (bits - 1) - 1
    return (np.round(signal * scale) / scale).astype(np.float32)


def _clip(freq, rate, dc=0.0, hiss_db=None, seed=0, bits=16):
    n = np.arange(rate // 4)
    signal = dc + (1.5 if dc else 1.2) * np.sin(2 * np.pi * freq * n / rate)
    if hiss_db is not None:
        signal = signal + np.random.default_rng(seed).normal(0, 10 ** (hiss_db / 20), len(n))
    return _quantise(np.clip(signal, 0.0, 0.9), bits)


def _staircase(hold=3, level=0.5, base=0.0, top=200, rest=300, hiss_db=None, seed=0):
    steps = int(round((level - base) * 127))
    up = np.repeat(base + np.arange(steps + 1) / 127, hold)
    parts = [np.full(500, base)]
    for _ in range(5):
        parts += [up, np.full(top, up[-1]), up[::-1], np.full(rest, base)]
    signal = np.concatenate(parts)
    if hiss_db is not None:
        signal = signal + np.random.default_rng(seed).normal(0, 10 ** (hiss_db / 20), len(signal))
    return _quantise(signal, 8)


# 3 kHz at 48 kHz on the 0.45 offset leaves one sample between its rails: the shape of a two-step pedestal.
@pytest.mark.parametrize("freq, dc", [(1000, 0.0), (1000, 0.45), (3000, 0.0)])
def test_a_rate_locked_clip_landing_on_its_rail_is_clipped(freq, dc):
    assert declip_threshold.plateau_clipped(_clip(freq, 48000, dc), 48000)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_rate_locked_clip_under_hiss_is_clipped(seed):
    assert declip_threshold.plateau_clipped(_clip(1000, 48000, hiss_db=-60, seed=seed), 48000)


@pytest.mark.parametrize("hold", [2, 3, 4, 6])
@pytest.mark.parametrize("base", [0.0, 0.02, -0.3])
def test_b_8_bit_staircase_fade_is_a_pedestal(hold, base):
    assert not declip_threshold.plateau_clipped(_staircase(hold, base=base), 44100)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_b_staircase_under_faint_hiss_is_a_pedestal(seed):
    assert not declip_threshold.plateau_clipped(_staircase(3, level=0.3, hiss_db=-60, seed=seed), 48000)


def test_a_quarter_cosine_fade_still_a_pedestal():
    ramp = np.linspace(0, 1, 109)
    up, down = 0.5 * np.sin(ramp * np.pi / 2), 0.5 * np.cos(ramp * np.pi / 2)
    signal = np.concatenate([np.zeros(500)] + [np.concatenate((up, np.full(200, 0.5), down, np.zeros(200)))] * 5)
    assert not declip_threshold.plateau_clipped(_quantise(signal), 48000)


def test_stair_landing_refuses_unequal_holds_and_rising_steps():
    tol = 1e-6
    assert declip_threshold._stair_landing(-0.1, np.array([0, -0.1, 0, -0.1, -0.1, 0.0]), tol) is None
    assert declip_threshold._stair_landing(-0.1, np.array([0, 0.1, 0, 0.1, 0, 0.1, 0, 0.1]), tol) is None
    assert declip_threshold._stair_landing(-0.1, np.array([0, -0.1, 0, -0.1, 0, -0.1, 0, -0.1, 0, 0, 0]), tol) == (8, 2)


def test_overshoot_needs_three_samples_and_a_crest():
    values = np.array([0.9, 0.9, 0.9, 0.5])
    assert not declip_threshold._overshoots(values, 3, 1, 0.9, 3)
    assert not declip_threshold._overshoots(np.array([0.9, 0.8, 0.7, 0.6, 0.5]), 1, 1, 0.9, 3)
