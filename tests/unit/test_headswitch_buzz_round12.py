"""Round 12: each moved median scaled by its own energy; the inverted rule read against the change's own size."""

import pytest

from tests.unit.headswitch_audio import refused


@pytest.mark.parametrize(("period", "decay"), [(3.0, 0.5), (3.5, 0.85), (4.25, 0.75), (5.5, 0.7)])
def test_a_glitch_a_sample_early_is_kept(period, decay):
    assert not refused(period, decay, -1, 1, 1.0)


@pytest.mark.parametrize(("period", "decay"), [(3.0, 0.5), (3.75, 0.7), (4.25, 0.85), (5.0, 0.8)])
def test_an_inverted_change_a_sample_early_isrefused(period, decay):
    assert refused(period, decay, -1, -1, 1.0)


@pytest.mark.parametrize(("period", "amplitude"), [(3.0, 0.3), (3.5, 0.3), (3.25, 0.4), (3.75, 0.4)])
def test_a_small_glitch_a_sample_late_is_kept(period, amplitude):
    assert not refused(period, 0.5, 1, 1, amplitude)
