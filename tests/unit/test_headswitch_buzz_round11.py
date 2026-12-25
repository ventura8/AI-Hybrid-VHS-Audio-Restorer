"""Round 11 of the head-switch buzz repair: a real glitch a sample off a fast-ringing median is kept, NaN refuses nothing."""

import numpy as np

from modules import headswitch_buzz


def _fs3_template():
    """A glitch ringing at fs/3: its one-sample shift correlates -0.41 with it."""
    n = np.arange(16)
    return 0.9**n * np.cos(2.0 * np.pi * n / 3.0)


def test_a_glitch_a_sample_off_an_fs3_ringing_median_is_kept():
    """Round 10 dropped the shift and refused this field as programme; round 9 kept it."""
    template = _fs3_template()
    rng = np.random.default_rng(11)
    changes = template + rng.normal(0.0, 0.02, (20, len(template)))
    changes[5] = headswitch_buzz._shift(template, 1)
    refused = headswitch_buzz.programme_fields(changes, np.zeros(20, dtype=np.int64))
    assert not list(np.flatnonzero(refused))


def test_an_inverted_fs3_change_is_still_refused():
    template = _fs3_template()
    rng = np.random.default_rng(12)
    changes = template + rng.normal(0.0, 0.02, (20, len(template)))
    changes[5] = -template
    refused = headswitch_buzz.programme_fields(changes, np.zeros(20, dtype=np.int64))
    assert list(np.flatnonzero(refused)) == [5]


def test_a_non_finite_median_refuses_nothing():
    changes = np.ones((10, 8))
    changes[:, 3] = np.nan
    refused = headswitch_buzz._off_template(changes, np.zeros(10))
    assert not refused.any()
