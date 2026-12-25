"""Round 8 of the head-switch buzz repair: a field whose fill reads as programme keeps the audio it had."""

import numpy as np
from scipy.signal import lfilter

from modules import headswitch_buzz

SAMPLE_RATE = 44100
FIELD_RATE = 60000.0 / 1001.0


def _tape(seed=7, hit=0.1):
    """(programme, programme plus buzz, the hit spans' mask): a wow train under AR noise, a decaying programme
    transient of the train's polarity on the tracked position of clustered off-fit fields."""
    rng = np.random.default_rng(seed)
    count = int(12.0 * SAMPLE_RATE)
    programme = lfilter([1.0], [1.0, -0.95], rng.normal(0.0, 0.01, count))
    period = SAMPLE_RATE / FIELD_RATE
    field = np.arange(1, int(12.0 * FIELD_RATE) - 2)
    wow = sum(
        depth / 100 / (2 * np.pi * rate) * np.sin(2 * np.pi * rate * field / FIELD_RATE)
        for depth, rate in ((0.3, 1.5), (0.3, 8.0), (0.3, 20.0))
    )
    true = np.round(field * period + wow * SAMPLE_RATE).astype(np.int64)
    glitch = np.zeros(count)
    for instant in true:
        glitch[slice(instant, instant + 12)] += 0.05 * np.exp(-np.arange(12) / 3.0)
    mask = np.zeros(count, dtype=bool)
    for place in _hit_places(true, period):
        programme[slice(place, place + 150)] += hit * np.exp(-np.arange(150) / 25.0)
        mask[slice(place - 40, place + 150)] = True
    return programme, programme + glitch, mask


def _hit_places(true, period):
    """The tracked positions of up to 12 clusters of up to 8 consecutive off-fit fields."""
    radius = int(round(headswitch_buzz.WOW_TRACK_RADIUS_S * SAMPLE_RATE))
    centres = headswitch_buzz.tracked_positions(true, period, radius)
    off = np.flatnonzero(np.abs(true - centres) > radius)
    fields = [index for start in off[slice(None, None, max(1, len(off) // 12))][:12] for index in range(start, start + 8) if index in off]
    return [int(round(centres[index])) for index in fields]


def _snr(programme, audio, mask):
    """The programme over the error in dB within the mask."""
    return 10.0 * np.log10(np.sum(programme[mask] ** 2) / np.sum((audio - programme)[mask] ** 2))


def test_programme_transients_on_the_glitches_are_no_worse_than_unrepaired():
    """Round 7 read 16.34 dB over these spans against the unrepaired 18.56; the repair now beats both, whole too."""
    programme, mixed, mask = _tape()
    change = headswitch_buzz.repair(mixed, 0, len(mixed), SAMPLE_RATE)
    repaired = mixed - change
    assert _snr(programme, repaired, mask) >= _snr(programme, mixed, mask)
    assert _snr(programme, repaired, slice(None)) > _snr(programme, mixed, slice(None)) + 1.0


def test_programme_fields_refuse_an_outsized_an_off_shape_and_an_opposed_change():
    template = np.array([0.0, 0.0, 1.0, 0.6, 0.3, 0.1])
    rng = np.random.default_rng(1)
    changes = template + rng.normal(0.0, 0.02, (20, len(template)))
    changes[3] *= 5.0
    changes[7] = -template
    changes[11] = np.roll(template, 3)
    refused = headswitch_buzz.programme_fields(changes, np.zeros(20, dtype=np.int64))
    assert sorted(np.flatnonzero(refused)) == [3, 7, 11]


def test_programme_fields_read_each_head_and_skip_a_short_one():
    template = np.array([0.0, 1.0, 0.5, 0.2])
    changes = np.concatenate([np.tile(template, (10, 1)), np.tile(-template, (10, 1))])
    heads = np.repeat([0, 1], 10)
    assert not headswitch_buzz.programme_fields(changes, heads).any()
    assert not headswitch_buzz.programme_fields(changes[:4], heads[:4]).any()
    assert not headswitch_buzz.programme_fields(np.zeros((10, 4)), np.zeros(10, dtype=np.int64)).any()


def test_keep_programme_puts_back_a_refused_gap():
    unfilled = np.zeros(3200)
    repaired = unfilled.copy()
    instants = np.arange(20) * 150 + 100
    for instant in instants:
        repaired[slice(instant - 2, instant + 3)] = -np.array([0.0, 1.0, 0.6, 0.3, 0.1])
    repaired[slice(instants[4] - 2, instants[4] + 3)] = 5.0
    headswitch_buzz.keep_programme(repaired, unfilled, instants, 2, 3, 150.0)
    assert np.all(repaired[slice(instants[4] - 2, instants[4] + 3)] == 0.0)
    assert repaired[instants[5] - 1] == -1.0
