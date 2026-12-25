"""Round 9 of the head-switch buzz repair: dense-train heads, a reference median over every field, and the fill
error loud programme allows."""

import numpy as np
from scipy.signal import lfilter

from modules import headswitch_buzz

SAMPLE_RATE = 44100


def test_heads_hold_over_long_gaps_with_the_period_off():
    """A 50 Hz train read with its period 0.1% off: glitches kept about 600 fields apart keep their true parity."""
    period = SAMPLE_RATE / 50.0
    fields = np.arange(3000)
    instants = np.round(fields * period).astype(np.int64)
    kept = np.array([0, 601, 1200, 1801, 2402])
    heads = headswitch_buzz.field_heads(instants, period * 1.001)[kept]
    assert list(heads) == list(kept % 2)
    assert list(headswitch_buzz.field_indices(instants[kept], period * 1.001) % 2) != list(kept % 2)


def test_judged_fields_are_read_against_every_field_of_their_head():
    """Twenty typical changes and four outliers: only the outliers are judged, and the median of all refuses them."""
    template = np.array([0.0, 1.0, 0.6, 0.3])
    changes = np.tile(template, (24, 1))
    changes[20:] *= 6.0
    refused = headswitch_buzz.programme_fields(changes, np.zeros(24, dtype=np.int64))
    assert list(np.flatnonzero(refused)) == [20, 21, 22, 23]
    assert not headswitch_buzz.programme_fields(changes[20:], np.zeros(4, dtype=np.int64)).any()


def test_keep_programme_judges_only_the_filled_fields():
    reference = np.zeros(3200)
    instants = np.arange(20) * 150 + 100
    for instant in instants:
        reference[slice(instant - 2, instant + 3)] = np.array([0.0, 1.0, 0.6, 0.3, 0.1])
    repaired = np.zeros(3200)
    unfilled = repaired.copy()
    repaired[slice(instants[4] - 2, instants[4] + 3)] = -5.0
    judged = np.zeros(20, dtype=bool)
    judged[[4, 5]] = True
    headswitch_buzz.keep_programme(repaired, unfilled, instants, 2, 3, 150.0, train=(reference, judged))
    assert np.all(repaired[slice(instants[4] - 2, instants[4] + 3)] == 0.0)


def _speech_tape(seed=3):
    """(programme, programme plus buzz, the loud span): quiet AR noise with 4 s of loud voiced speech in the middle."""
    rng = np.random.default_rng(seed)
    count = int(12.0 * SAMPLE_RATE)
    programme = lfilter([1.0], [1.0, -0.95], rng.normal(0.0, 0.005, count))
    loud = slice(int(4.0 * SAMPLE_RATE), int(8.0 * SAMPLE_RATE))
    t = np.arange(loud.stop - loud.start) / SAMPLE_RATE
    pitch = 140.0 + 20.0 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(pitch) / SAMPLE_RATE
    voiced = sum(np.sin(k * phase) / k**1.5 for k in range(1, 25))
    syllables = 0.6 + 0.4 * np.sin(2 * np.pi * 4.0 * t) ** 2
    programme[loud] += 0.3 * voiced * syllables
    period = SAMPLE_RATE / 50.0
    glitch = np.zeros(count)
    for instant in np.round(np.arange(1, 598) * period).astype(np.int64):
        glitch[slice(instant, instant + 12)] += 0.15 * np.exp(-np.arange(12) / 3.0)
    return programme, programme + glitch, loud


def test_real_buzz_under_loud_speech_is_still_repaired():
    """Round 8 refused every loud field, the error 5.9 dB under the buzz alone; round 9 takes it 12.0 dB down."""
    programme, mixed, loud = _speech_tape()
    repaired = mixed - headswitch_buzz.repair(mixed, 0, len(mixed), SAMPLE_RATE)
    before = np.sum((mixed - programme)[loud] ** 2)
    after = np.sum((repaired - programme)[loud] ** 2)
    assert 10.0 * np.log10(before / after) > 10.0
