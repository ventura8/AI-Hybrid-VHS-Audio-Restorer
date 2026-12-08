"""Review fix 9: a ramp that lands on its level part way through its final step is a pedestal, while a clip's edge cut
short by its other rail and a hissy clip (whatever the noise draw) still read clipped."""

import numpy as np
import pytest

from modules import declip_threshold


def _quantise(signal, bits=16):
    scale = 2 ** (bits - 1) - 1
    return (np.round(signal * scale) / scale).astype(np.float32)


def _partial_step_pedestals(hold, level=0.5, ramp=100, count=5):
    step = level / (ramp - 0.5)
    up = np.minimum(step * np.arange(ramp + 1), level)
    down = np.maximum(level - step * np.arange(ramp + 1), 0)
    parts = [np.zeros(500)]
    for _ in range(count):
        parts += [up, np.full(200, level), down, np.zeros(hold)]
    return _quantise(np.concatenate(parts))


def _clip(freq, rate, dc=0.0, lo=0.0, hiss_db=None, seed=0, bits=16):
    n = np.arange(rate // 4)
    signal = dc + (1.5 if dc else 1.2) * np.sin(2 * np.pi * freq * n / rate)
    if hiss_db is not None:
        signal = signal + np.random.default_rng(seed).normal(0, 10 ** (hiss_db / 20), len(n))
    return _quantise(np.clip(signal, lo, 0.9), bits)


@pytest.mark.parametrize("rate", [44100, 48000])
@pytest.mark.parametrize("hold", [5, 8, 16, 40])
def test_a_ramp_landing_part_way_through_its_step_is_a_pedestal(rate, hold):
    assert not declip_threshold.plateau_clipped(_partial_step_pedestals(hold), rate)


@pytest.mark.parametrize("rate", [48000, 96000])
@pytest.mark.parametrize("lo", [0.0, 0.05])
def test_an_8_bit_offset_clip_whose_edge_curves_inside_a_quantum_reads_clipped(rate, lo):
    assert declip_threshold.plateau_clipped(_clip(1000, rate, dc=0.45, lo=lo, bits=8), rate)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("hiss_db", [-50, -40])
def test_a_hissy_clip_reads_clipped_for_every_draw(hiss_db, seed):
    assert declip_threshold.plateau_clipped(_clip(1000, 44100, hiss_db=hiss_db, seed=seed), 44100)


def test_a_steady_landing_cut_short_takes_the_short_hold():
    ramp = np.concatenate(([-0.02], np.full(16, -0.01), [-0.004]))
    assert declip_threshold._hold_length(ramp, 0.9, 1e-6, 44100) == declip_threshold.SHORT_HOLD
    curve = np.concatenate(([-0.02], np.linspace(-0.01, -0.012, 16), [-0.004]))
    assert declip_threshold._hold_length(curve, 0.9, 1e-6, 44100) == 64


def test_a_cut_short_landing_after_too_few_moves_takes_the_full_hold():
    ramp = np.concatenate(([-0.02], np.full(15, -0.01), [-0.004]))
    assert declip_threshold._hold_length(ramp, 0.9, 1e-6, 44100) == 64


def test_a_whole_step_landing_on_a_noisy_side_takes_the_full_hold():
    assert declip_threshold._hold_length(np.full(4, -0.1), 0.9, 1e-6, 44100) == declip_threshold.SHORT_HOLD
    assert declip_threshold._hold_length(np.full(4, -0.1), 0.9, declip_threshold.NOISE_CAP, 44100) == 64


def test_steady_reads_a_quantised_ramp_and_rejects_a_curve():
    assert declip_threshold._steady(np.array([-0.1]), 1e-6)
    assert declip_threshold._steady(np.array([-0.1, -0.1, -0.1]), 1e-6)
    assert declip_threshold._steady(np.array([-0.1, -0.1001, -0.1, -0.1001]), 1e-6)
    assert not declip_threshold._steady(np.array([-0.1, -0.1001, -0.1003, -0.1006]), 1e-6)
