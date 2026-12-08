"""Round 13: the closest shift decides near fs/2; fills never read non-finite context; heads counted over the train."""

import numpy as np
import pytest

from modules import headswitch_buzz

LENGTH = 16
FIELDS = 20
FIELD = 5
RATE = 48000
FIELD_RATE = 50.0


def _refused(period, decay, phase, step, polarity, amplitude):
    """Whether `programme_fields` refuses one field whose change is the head's glitch moved, scaled and signed."""
    k = np.arange(LENGTH)
    template = decay**k * np.cos(2.0 * np.pi * k / period + phase)
    changes = template + np.random.default_rng(0).normal(0.0, 0.02, (FIELDS, LENGTH))
    changes[FIELD] = polarity * amplitude * headswitch_buzz._shift(template, step)
    refused = headswitch_buzz.programme_fields(changes, np.zeros(FIELDS, dtype=np.int64))
    assert refused.sum() - refused[FIELD] == 0
    return bool(refused[FIELD])


@pytest.mark.parametrize(("period", "decay", "step"), [(2.25, 0.6, -1), (2.25, 0.8, -1), (2.25, 0.9, -1), (2.5, 0.7, -1)])
def test_a_glitch_a_sample_off_near_nyquist_is_kept_and_its_inverse_refused(period, decay, step):
    assert not _refused(period, decay, 0.0, step, 1, 1.0)
    assert _refused(period, decay, 0.0, step, -1, 1.0)


def _impulses(seconds=6.0):
    rng = np.random.default_rng(0)
    signal = 0.05 * rng.standard_normal(int(seconds * RATE))
    for index in range(int(seconds * FIELD_RATE)):
        signal[int(100 + index * RATE / FIELD_RATE)] += 0.5
    return signal


def test_a_non_finite_sample_in_the_lsar_context_leaves_the_span_alone():
    signal = _impulses()
    signal[3800] = np.nan
    assert headswitch_buzz.repair(signal, 3850, len(signal), RATE) is None


def test_a_non_finite_sample_in_the_burg_context_leaves_the_span_alone():
    signal = _impulses()
    signal[9000] = np.nan
    assert headswitch_buzz.repair(signal, 9200, len(signal), RATE) is None
    assert not headswitch_buzz._finite_around(signal, 9200, len(signal), headswitch_buzz.LSAR_MAX_SAMPLES + 1)


def test_a_finite_context_is_repaired():
    signal = _impulses()
    change = headswitch_buzz.repair(signal, 3850, len(signal), RATE)
    assert change is not None and np.all(np.isfinite(change))


def test_a_refused_field_keeps_the_audio_from_before_its_fill():
    unfilled = np.linspace(0.0, 1.0, 400)
    instants = np.arange(10, 400, 20)
    repaired = unfilled.copy()
    repaired[instants] -= 1.0
    reference = unfilled.copy()
    reference[instants[:-1]] += 5.0
    reference[instants[-1]] -= 5.0
    headswitch_buzz.keep_programme(repaired, unfilled, instants, 1, 1, 20.0, train=(reference, np.ones(len(instants), dtype=bool)))
    assert repaired[instants[-1]] == unfilled[instants[-1]]
    assert repaired[instants[0]] == unfilled[instants[0]] - 1.0


def test_a_glitch_dropped_at_the_start_keeps_the_heads():
    """The heads are counted over the whole train: the first glitch, too near the start for a template, is field 0."""
    rate, period = 32000, 640.0
    signal = 0.001 * np.random.default_rng(1).standard_normal(4 * rate)
    instants = np.arange(10, len(signal) - 64, period).astype(np.int64)
    shapes = np.array([(0.3, -0.2, 0.1), (-0.25, 0.15, -0.05)])
    signal[instants[:, None] + np.arange(3)] += shapes[np.arange(len(instants)) % 2]
    fields = headswitch_buzz.field_indices(instants, period)[1:]
    heads = headswitch_buzz._quiet_frames(signal, instants[1:], fields, 32, period)
    assert np.median(heads[0], axis=0)[32] == pytest.approx(0.3, abs=0.01)
    assert headswitch_buzz.subtract_template(signal, instants, rate, period)
    assert np.max(np.abs(signal[slice(instants[2], None)])) < 0.02
