"""Round 6 of the head-switch buzz detector: `retrack` moves a field only where the train's polarity backs the move,
and keeps every field.
"""

import numpy as np

from modules import headswitch_buzz


def _wow_flutter_speech(rate=48000, field=50.0, seconds=20.0, seed=20):
    """(signal, glitch instants) under 0.3 % wow at 8 Hz plus 0.1 % flutter at 20 Hz, over speech-like bursts."""
    rng = np.random.default_rng(seed)
    period, positions, position = rate / field, [], 0.3 * rate / field
    while position < seconds * rate - 3:
        positions.append(position)
        swing = 0.003 * np.sin(2 * np.pi * 8 * position / rate) + 0.001 * np.sin(2 * np.pi * 20 * position / rate + 1)
        position += period * (1.0 + swing)
    instants = np.round(np.asarray(positions)).astype(np.int64)
    count = int(seconds * rate)
    signal = rng.normal(0.0, 0.05, count)
    time = np.arange(count) / rate
    syllables = np.clip(np.sin(2 * np.pi * 4 * time + rng.uniform(0, 6)), 0, None) ** 2
    pulses = np.zeros(count)
    pulses[np.arange(0, count, rate / rng.uniform(100, 200)).astype(int)] = 1.0
    pulses = np.convolve(pulses, np.exp(-np.arange(200) / 30) * np.sin(np.arange(200) * 0.3), "same")
    signal += syllables * pulses * 0.2
    signal[instants] += 0.2
    return signal, instants


def _hits_and_strays(signal, instants, rate):
    found = headswitch_buzz.detect(signal, rate)[0]
    distance = np.abs(found[:, None] - instants[None, :])
    return int((distance.min(axis=0) <= 1).sum()), int((distance.min(axis=1) > 1).sum())


def test_wow_with_flutter_is_no_worse_than_retrack_off(monkeypatch):
    """The review's case, PAL 48 kHz with speech at 0.2 / 0.05: round 5 read 735 / 264, `retrack` off 918 / 81."""
    signal, instants = _wow_flutter_speech()
    hits, strays = _hits_and_strays(signal, instants, 48000)
    monkeypatch.setattr(headswitch_buzz, "retrack", lambda envelope, found, period, radius, signed=None: found)
    off_hits, off_strays = _hits_and_strays(signal, instants, 48000)
    assert hits >= off_hits
    assert strays <= off_strays


def test_retrack_drops_no_field():
    """Fields that converge on one peak are all kept: the one nearer its fit takes it, the other keeps its own."""
    rng = np.random.default_rng(0)
    instants = np.sort(rng.integers(0, 199000, 300)).astype(np.int64)
    assert len(headswitch_buzz.retrack(rng.random(200000), instants, 882.0, 2)) == 300


def test_distinct_fields_sends_the_farther_field_back():
    chosen = np.asarray([100, 500, 500, 900])
    instants = np.asarray([100, 490, 520, 900])
    centres = np.asarray([100.0, 499.0, 505.0, 900.0])
    assert headswitch_buzz.distinct_fields(chosen, instants, centres).tolist() == [100, 500, 520, 900]


def test_distinct_fields_sends_back_only_the_fields_still_colliding():
    """Round 7: field 1 returns to 520, so field 2 returns too; field 0 keeps its move (round 6 reverted all)."""
    chosen = np.asarray([500, 500, 520])
    instants = np.asarray([490, 520, 530])
    centres = np.asarray([500.0, 500.0, 520.0])
    assert headswitch_buzz.distinct_fields(chosen, instants, centres).tolist() == [500, 520, 530]


def test_signed_score_keeps_a_glitch_the_fit_misses():
    """A field off its fit stays where the peak near the fit reads less glitch score than its own (other polarity)."""
    envelope = np.ones(6000)
    instants = np.asarray([1000, 2000, 3000, 4010, 5000])
    envelope[instants] = 20.0
    envelope[4000] = 15.0
    signed = envelope.copy()
    signed[4000] = -15.0
    assert headswitch_buzz.retrack(envelope, instants, 1000.0, 2, signed).tolist() == instants.tolist()


def test_signed_score_moves_a_programme_peak_back():
    """A field on a programme peak of the other polarity moves to the train's glitch near its fit."""
    envelope = np.ones(6000)
    instants = np.asarray([1000, 2000, 3000, 4010, 5000])
    envelope[instants] = 20.0
    envelope[4000] = 15.0
    signed = envelope.copy()
    signed[4010] = -20.0
    assert headswitch_buzz.retrack(envelope, instants, 1000.0, 2, signed).tolist() == [1000, 2000, 3000, 4000, 5000]
