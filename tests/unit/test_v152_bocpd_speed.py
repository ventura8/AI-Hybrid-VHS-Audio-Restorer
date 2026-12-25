"""The table-driven BOCPD (`modules/vhs_segments.py`) holds the cuts of the per-row reference it replaced."""

import numpy as np
import pytest
import scipy.special

from modules import vhs_segments as vs

NAMES = ["floor", "floor", "hum_db", "whistle_db", "clicks", "clip", "balance_db", "corr", "route", "route", "route"]


def _reference_step(state, row, prior, log_hazard):
    """The v1.5.2 per-row step: the predictive recomputed for every kept run, a full sort, logsumexp twice."""
    log_p, counts, sums = state
    mu0, noise = prior
    post_var = 1.0 / (1.0 / vs.BOCPD_PRIOR_VAR + counts[:, None] / noise)
    post_mean = post_var * (mu0 / vs.BOCPD_PRIOR_VAR + sums / noise)
    var = post_var + noise
    joint = log_p - 0.5 * (np.log(2 * np.pi * var) + (row - post_mean) ** 2 / var).sum(axis=1)
    log_p = np.concatenate([[scipy.special.logsumexp(joint) + log_hazard[0]], joint + log_hazard[1]])
    counts = np.concatenate([[0.0], counts + 1.0])
    sums = np.concatenate([np.zeros((1, len(row))), sums + row])
    keep = np.argsort(log_p)[::-1][: vs.BOCPD_KEEP]
    log_p = log_p[keep]
    return log_p - scipy.special.logsumexp(log_p), counts[keep], sums[keep]


def _reference_noise(x):
    steps = np.diff(x, axis=0)
    mad = np.median(np.abs(steps - np.median(steps, axis=0)), axis=0) / 0.6745
    return np.maximum(mad**2 / 2.0, vs.BOCPD_MIN_VAR)


def _reference_starts(x, hazard_rows):
    hazard = 1.0 / max(float(hazard_rows), 1.0)
    log_hazard = (np.log(hazard), np.log1p(-hazard))
    prior = (x.mean(axis=0), _reference_noise(x))
    state = (np.zeros(1), np.zeros(1), np.zeros((1, x.shape[1])))
    starts = np.zeros(len(x), dtype=int)
    for t, row in enumerate(x):
        state = _reference_step(state, row, prior, log_hazard)
        starts[t] = t + 1 - int(state[1][int(np.argmax(state[0]))])
    return starts


def _tape(seed, rows=3000, steps=8, noise=0.2):
    rng = np.random.default_rng(seed)
    x = np.zeros((rows, len(NAMES)))
    for lo in np.sort(rng.choice(np.arange(100, rows - 100), steps, replace=False)):
        x[lo:] += rng.normal(0.0, 1.5, len(NAMES))
    return x + noise * rng.standard_normal(x.shape)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("hazard_rows", [300.0, vs.BOCPD_LAMBDA_ROWS])
def test_run_starts_match_the_reference(seed, hazard_rows):
    """Every row's likeliest run start is the reference's, at a short and the default hazard."""
    x = _tape(seed, noise=0.1 + 0.1 * seed)
    assert np.array_equal(vs.map_run_starts(x, hazard_rows), _reference_starts(x, hazard_rows))


@pytest.mark.parametrize("seed", range(6))
def test_cuts_match_the_reference(seed, monkeypatch):
    """The cuts and their kinds are the reference's on seeded tapes with steps."""
    x = _tape(seed + 100, rows=2400, steps=5)
    fast = vs.bocpd_cuts(x, NAMES, 40)
    monkeypatch.setattr(vs, "map_run_starts", _reference_starts)
    assert fast == vs.bocpd_cuts(x, NAMES, 40)
    assert fast


def test_a_short_track_keeps_every_run():
    """Under `BOCPD_KEEP` rows nothing is pruned, and the starts still match."""
    x = np.random.default_rng(7).standard_normal((60, len(NAMES)))
    assert np.array_equal(vs.map_run_starts(x), _reference_starts(x, vs.BOCPD_LAMBDA_ROWS))
