"""Review fix 6: a 16-bit low-frequency clip riding a DC offset is a clip, not a pedestal."""

import numpy as np
import pytest

from modules import declip_threshold

RATE = 44100


def _wave(freq, dc, amp, rail=0.9, seconds=1.0):
    n = np.arange(int(RATE * seconds))
    return np.clip(dc + amp * np.sin(2 * np.pi * freq * n / RATE), -1.0, rail)


def _q16(signal):
    return (np.round(signal * 32767.0) / 32767.0).astype(np.float32)


@pytest.mark.parametrize("freq,dc,amp", [(20, 0.35, 0.65), (15, 0.4, 0.6)])
def test_dc_offset_low_frequency_16bit_clip_reads_clipped(freq, dc, amp):
    assert declip_threshold.polarity_clipped(_q16(_wave(freq, dc, amp)))


@pytest.mark.parametrize("quantise", [_q16, lambda signal: signal.astype(np.float32)])
@pytest.mark.parametrize("freq,dc,amp", [(30, 0.3, 0.7), (30, 0.0, 1.2), (20, 0.35, 0.65)])
def test_controls_still_read_clipped(quantise, freq, dc, amp):
    assert declip_threshold.polarity_clipped(quantise(_wave(freq, dc, amp)))


def test_decaying_burst_still_reads_clipped():
    n = np.arange(RATE)
    burst = np.clip(1.5 * np.exp(-n / RATE) * np.sin(2 * np.pi * 12 * n / RATE), -0.9, 0.9)
    assert declip_threshold.polarity_clipped(_q16(burst))


def test_short_hold_settles_only_after_a_ramp():
    """Review fix 7: a short hold reached by a ramp is a pedestal; one reached by a smooth turn (a trough) is not."""
    ramp = np.concatenate([np.linspace(0.5, 0.1, 10), np.full(10, 0.1), np.linspace(0.1, 0.5, 10)])
    assert declip_threshold._settles(ramp, 0, 1, 0.5)
    trough = _q16(0.3 + 0.2 * np.cos(2 * np.pi * 20 * np.arange(RATE // 20) / RATE)).astype(np.float64)
    assert not declip_threshold._settles(trough, 0, 1, 0.5)
    hold = int(round(declip_threshold.SETTLE_S * RATE))
    long_hold = np.concatenate([np.linspace(0.5, 0.1, 10), np.full(hold, 0.1)])
    assert declip_threshold._settles(long_hold, 0, 1, 0.5)
