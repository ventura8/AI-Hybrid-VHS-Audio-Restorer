"""The tracked print's combined factor: one cap over the level scale and the SPP raise together, ramped at each step."""

import numpy as np
import pytest

from modules import reference_suppress

FRAMES = 400
STEP_S = 1024 / 48000.0


def _stepped_plan(scale_db, raise_db, ramped):
    """A plan whose scale and per-bin raise both step at frame 200, ramped as `_tracked` ramps them or not."""
    times = np.arange(FRAMES) * STEP_S
    scale = np.where(np.arange(FRAMES) < 200, 1.0, 10.0 ** (scale_db / 10.0))
    scenes = (np.arange(FRAMES) >= 200).astype(np.int64)
    raises = np.array([np.ones(4), np.full(4, 10.0 ** (raise_db / 10.0))])
    if ramped:
        weights = reference_suppress.ramp(reference_suppress.scene_weights(scenes, 2), times)
        return reference_suppress.FramePlan(reference_suppress.ramp(scale, times), weights, raises, {})
    return reference_suppress.FramePlan(scale, scenes, raises, {})


def _factors_db(plan):
    return np.array([10.0 * np.log10(plan.noise_factor(frame)) for frame in range(FRAMES)])


@pytest.mark.parametrize(("bounded", "limit"), [(True, 3.0), (False, 12.0)])
def test_the_combined_factor_stays_within_the_cap(monkeypatch, bounded, limit):
    monkeypatch.setattr(reference_suppress, "TRACKED_PRINT_BOUNDED", bounded)
    monkeypatch.setattr(reference_suppress, "TRACKED_PRINT_MAX_RAISE_DB", 3.0)
    plan = _stepped_plan(limit, limit, ramped=False)
    factors = _factors_db(plan)
    assert factors.max() <= limit + 1e-9
    assert factors.min() >= 0.0
    assert plan.peak_db() == pytest.approx(limit)


def test_the_factor_ramps_across_a_step(monkeypatch):
    monkeypatch.setattr(reference_suppress, "TRACKED_PRINT_BOUNDED", False)
    factors = _factors_db(_stepped_plan(6.0, 6.0, ramped=True))
    assert np.max(np.abs(np.diff(factors))) < 1.0
    assert np.all(factors[0] == 0.0)
    assert factors[-1] == pytest.approx(np.full(4, 12.0))


def test_a_plain_plan_keeps_its_ones():
    plan = reference_suppress.FramePlan(np.ones(5), np.zeros(5, dtype=int), np.ones((1, 3)), {})
    assert all(np.array_equal(plan.noise_factor(frame), np.ones(3)) for frame in range(5))
