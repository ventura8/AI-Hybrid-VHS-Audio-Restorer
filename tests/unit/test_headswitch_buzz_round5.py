"""Round 5 of the head-switch buzz detector: `retrack` follows flutter, reads the edges and gaps, and 0 turns it off.

Exact one-sample glitches at 20 over a noise envelope, as the reviewer's probes built them.
"""

import numpy as np
import pytest

from modules import headswitch_buzz

FLUTTER_GRID = [
    (rate, field, wow, hz)
    for rate in (44100, 48000)
    for field in (50.0, 60000.0 / 1001.0)
    for wow in (0.001, 0.002, 0.003)
    for hz in (1.0, 2.0, 4.0, 8.0)
]


def _glitches(rate, field, wow, hz, seconds=10.0, phase=np.pi / 2):
    """(envelope, glitch instants, period) of a train whose period swings by `wow` at `hz`."""
    period = rate / field
    positions, position = [], 0.3 * period
    while position < seconds * rate - 1:
        positions.append(position)
        position += period * (1.0 + wow * np.sin(2 * np.pi * hz * position / rate + phase))
    instants = np.round(np.asarray(positions)).astype(np.int64)
    envelope = np.abs(np.random.default_rng(0).normal(0.0, 1.0, int(seconds * rate)))
    envelope[instants] = 20.0
    return envelope, instants, period


def _radius(rate):
    return int(round(headswitch_buzz.WOW_TRACK_RADIUS_S * rate))


@pytest.mark.parametrize("rate, field, wow, hz", FLUTTER_GRID)
def test_retrack_keeps_exact_glitches_under_flutter(rate, field, wow, hz):
    """0.1-0.3 % flutter at 1-8 Hz moves no exact glitch off (round 4's median moved 1,739 of 3,000)."""
    envelope, instants, period = _glitches(rate, field, wow, hz)
    assert np.array_equal(headswitch_buzz.retrack(envelope, instants, period, _radius(rate)), instants)


def test_retrack_reads_the_edges_without_bias():
    """0.3 % wow at 0.5 Hz bends the train at both ends; their fields stay on their glitches."""
    envelope, instants, period = _glitches(48000, 50.0, 0.003, 0.5, seconds=60.0)
    assert np.array_equal(headswitch_buzz.retrack(envelope, instants, period, 2), instants)


def test_retrack_reads_the_fields_after_a_gap():
    """Eight fields missing under 0.2 % wow: the fields on either side keep their glitches."""
    envelope, instants, period = _glitches(48000, 50.0, 0.002, 0.5, seconds=60.0)
    kept = np.delete(instants, np.arange(100, 108))
    assert np.array_equal(headswitch_buzz.retrack(envelope, kept, period, 2), kept)


def test_retrack_still_moves_a_stray_field_back():
    """A field found on a programme peak is moved back onto its neighbours' phase."""
    envelope, instants, period = _glitches(48000, 50.0, 0.001, 0.5)
    found = instants.copy()
    envelope[found[40] + 30] = 30.0
    found[40] += 30
    assert np.array_equal(headswitch_buzz.retrack(envelope, found, period, 2), instants)


def test_retrack_radius_zero_turns_it_off():
    """A zero radius returns the located glitches unchanged, as the constant's comment says."""
    envelope, instants, period = _glitches(48000, 50.0, 0.0, 1.0)
    found = instants.copy()
    found[5] += 30
    assert headswitch_buzz.retrack(envelope, found, period, 0) is found


def test_wow_track_radius_zero_reaches_retrack(monkeypatch):
    """`WOW_TRACK_RADIUS_S = 0` reaches `retrack` as a zero radius."""
    radii = []
    monkeypatch.setattr(headswitch_buzz, "WOW_TRACK_RADIUS_S", 0.0)
    monkeypatch.setattr(
        headswitch_buzz, "retrack", lambda envelope, instants, period, radius, signed=None: radii.append(radius) or instants
    )
    signal = 0.05 * np.random.default_rng(1).standard_normal(20 * 48000)
    time = 0.0
    while time < 20.0:
        signal[int(time * 48000)] += 0.15
        time += 0.02 * (1.0 + 0.001 * np.sin(np.pi * time))
    headswitch_buzz.detect(signal, 48000)
    assert radii == [0]


def test_retrack_short_trains():
    """No glitch, one glitch, or two fields: nothing to fit, each found on its own."""
    envelope = np.ones(5000)
    envelope[[100, 1060]] = 5.0
    assert not len(headswitch_buzz.retrack(envelope, np.asarray([], dtype=np.int64), 960.0, 2))
    assert headswitch_buzz.retrack(envelope, np.asarray([100]), 960.0, 2).tolist() == [100]
    assert headswitch_buzz.retrack(envelope, np.asarray([100, 1060]), 960.0, 2).tolist() == [100, 1060]
