"""A field's change for `headswitch_buzz.programme_fields`: the head's glitch moved, scaled and signed among noisy fields."""

import numpy as np

from modules import headswitch_buzz

LENGTH = 16
FIELDS = 20
FIELD = 5


def refused(period, decay, step, polarity, amplitude, phase=0.0):
    """Whether `programme_fields` refuses one field whose change is the head's glitch moved, scaled and signed."""
    k = np.arange(LENGTH)
    template = decay**k * np.cos(2.0 * np.pi * k / period + phase)
    changes = template + np.random.default_rng(0).normal(0.0, 0.02, (FIELDS, LENGTH))
    changes[FIELD] = polarity * amplitude * headswitch_buzz._shift(template, step)
    verdict = headswitch_buzz.programme_fields(changes, np.zeros(FIELDS, dtype=np.int64))
    assert verdict.sum() - verdict[FIELD] == 0
    return bool(verdict[FIELD])
