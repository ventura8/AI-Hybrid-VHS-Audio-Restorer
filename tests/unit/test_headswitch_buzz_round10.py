"""Round 10 of the head-switch buzz repair: a one-sample shift is offered only where it keeps the median's sign."""

import numpy as np

from modules import headswitch_buzz


def _nyquist_template():
    """A glitch ringing at fs/2: its sign flips sample to sample."""
    return (-0.9) ** np.arange(24)


def test_an_opposite_transient_on_a_nyquist_ringing_template_is_refused():
    """A transient of the opposite polarity a sample late: round 9 fitted it exactly to the template moved a sample,
    with a positive scale, and kept it; against the unmoved template it points the other way."""
    template = _nyquist_template()
    rng = np.random.default_rng(10)
    changes = template + rng.normal(0.0, 0.02, (20, len(template)))
    changes[7] = headswitch_buzz._shift(template, 1)
    refused = headswitch_buzz.programme_fields(changes, np.zeros(20, dtype=np.int64))
    assert list(np.flatnonzero(refused)) == [7]


def test_a_sign_flipping_shift_is_not_offered():
    template = _nyquist_template()
    scale, _ = headswitch_buzz._best_fit(headswitch_buzz._shift(template, 1)[None, :], template, float(template @ template))
    assert scale[0] < 0.0


def test_a_smooth_template_keeps_its_one_sample_shift():
    """A glitch a sample late on a smooth decaying median still fits with a positive scale (round 9 kept)."""
    template = np.array([0.0, 0.0, 1.0, 0.6, 0.3, 0.1, 0.0])
    scale, shape = headswitch_buzz._best_fit(np.roll(template, 1)[None, :], template, float(template @ template))
    assert scale[0] > 0.9
    assert shape[0] < 1e-9
