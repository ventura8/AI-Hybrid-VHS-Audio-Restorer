"""Round 12: each moved median scaled by its own energy; the inverted rule read against the change's own size."""

import numpy as np
import pytest

from modules import headswitch_buzz

LENGTH = 16
FIELDS = 20
FIELD = 5


def _refused(period, decay, step, polarity, amplitude):
    """Whether `programme_fields` refuses one field whose change is the head's glitch moved, scaled and signed."""
    k = np.arange(LENGTH)
    template = decay**k * np.cos(2.0 * np.pi * k / period)
    changes = template + np.random.default_rng(0).normal(0.0, 0.02, (FIELDS, LENGTH))
    changes[FIELD] = polarity * amplitude * headswitch_buzz._shift(template, step)
    refused = headswitch_buzz.programme_fields(changes, np.zeros(FIELDS, dtype=np.int64))
    assert refused.sum() - refused[FIELD] == 0
    return bool(refused[FIELD])


@pytest.mark.parametrize(("period", "decay"), [(3.0, 0.5), (3.5, 0.85), (4.25, 0.75), (5.5, 0.7)])
def test_a_glitch_a_sample_early_is_kept(period, decay):
    assert not _refused(period, decay, -1, 1, 1.0)


@pytest.mark.parametrize(("period", "decay"), [(3.0, 0.5), (3.75, 0.7), (4.25, 0.85), (5.0, 0.8)])
def test_an_inverted_change_a_sample_early_is_refused(period, decay):
    assert _refused(period, decay, -1, -1, 1.0)


@pytest.mark.parametrize(("period", "amplitude"), [(3.0, 0.3), (3.5, 0.3), (3.25, 0.4), (3.75, 0.4)])
def test_a_small_glitch_a_sample_late_is_kept(period, amplitude):
    assert not _refused(period, 0.5, 1, 1, amplitude)
