"""BOCPD (`modules/vhs_segments.py`) on degenerate, quantised, huge and bad tracks: finite, deterministic, reset."""

import sys
import warnings

import numpy as np
import pytest

from modules import vhs_segments as vs

NAMES = ["floor", "floor", "hum_db", "whistle_db", "clicks", "clip", "balance_db", "corr", "route", "route", "route"]


def _steps(rows, at, size=2.0, noise=0.2, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros((rows, len(NAMES)))
    for row in at:
        x[row:] += size
    return x + noise * rng.standard_normal(x.shape)


def _strict(call, *args):
    """`call(*args)` with overflow, invalid and divide-by-zero raised (underflow in exp is benign)."""
    with warnings.catch_warnings(), np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        warnings.simplefilter("error")
        return call(*args)


def _rows(cuts):
    return [row for row, _kind in cuts]


def test_log_sum_exp_of_nothing_finite_is_minus_inf():
    """All -inf or NaN gives -inf, never NaN; a finite value still dominates."""
    assert vs._log_sum_exp(np.full(4, -np.inf)) == -np.inf
    assert vs._log_sum_exp(np.array([np.nan, -np.inf])) == -np.inf
    assert vs._log_sum_exp(np.array([0.0, -np.inf])) == pytest.approx(0.0)


@pytest.mark.parametrize("value", [0.0, 3.5])
def test_a_constant_track_has_no_cut(value):
    """Zero variance everywhere: finite starts, every row in one run, no cut."""
    x = np.full((600, len(NAMES)), value)
    starts = _strict(vs.map_run_starts, x)
    assert not starts.any()
    assert not vs.bocpd_cuts(x, NAMES, 40)


def test_a_zero_variance_column_beside_a_step():
    """Columns that never move do not hide the step another column takes."""
    x = np.zeros((800, len(NAMES)))
    x[400:, 0] = 3.0
    assert _rows(_strict(vs.bocpd_cuts, x, NAMES, 40)) == [400]


def test_quantised_and_piecewise_constant_tracks_cut_at_their_steps():
    """Rounded to whole units, or held exactly flat between steps, the steps are still found."""
    assert _rows(vs.bocpd_cuts(np.round(_steps(1500, [500, 1000], size=3.0, noise=0.4)), NAMES, 40)) == [500, 1000]
    assert _rows(vs.bocpd_cuts(_steps(1500, [500, 1000], noise=0.0), NAMES, 40)) == [500, 1000]


def test_a_huge_finite_step_cuts_without_overflow():
    """A step of 1e5 units, under `BOCPD_MAX_UNITS`, squares without overflow and cuts where it steps."""
    x = _steps(1200, [600], size=1.0e5)
    assert _rows(_strict(vs.bocpd_cuts, x, NAMES, 40)) == [600]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, sys.float_info.max, -sys.float_info.max, 2.0 * vs.BOCPD_MAX_UNITS])
def test_a_bad_row_resets_and_never_poisons_the_tape(bad):
    """A bad row restarts the posterior (its start is the next row) but never cuts; the step after it still does."""
    x = _steps(1500, [1000])
    clean = vs.bocpd_cuts(x, NAMES, 40)
    x[300, 2] = bad
    starts = _strict(vs.map_run_starts, x)
    assert starts[300] == 301
    assert starts[-1] > 900
    assert _rows(vs.bocpd_cuts(x, NAMES, 40)) == _rows(clean) == [1000]


def test_every_row_bad_reads_one_reset_per_row():
    """With no good row at all every row restarts the posterior, and nothing cuts."""
    x = np.full((100, len(NAMES)), np.nan)
    assert np.array_equal(_strict(vs.map_run_starts, x), np.arange(1, 101))
    assert not vs.bocpd_cuts(x, NAMES, 10)


@pytest.mark.parametrize("rows", [0, 1, 2])
def test_tiny_tracks(rows):
    """0, 1 and 2 rows: one start per row, no warning, no cut."""
    x = np.ones((rows, len(NAMES)))
    assert len(_strict(vs.map_run_starts, x)) == rows
    assert not vs.bocpd_cuts(x, NAMES, 1)


@pytest.mark.parametrize("hazard_rows", [1.0, 0.5, 0.0, -10.0])
def test_a_hazard_of_one_row_or_less_starts_a_run_every_row(hazard_rows):
    """`hazard_rows` <= 1 clamps to a certain change: every row starts its own run, so nothing holds to cut."""
    x = _steps(300, [150])
    assert np.array_equal(_strict(vs.map_run_starts, x, hazard_rows), np.arange(1, 301))
    assert not vs.bocpd_cuts(x, NAMES, 20, hazard_rows)


def test_a_long_track_keeps_its_steps():
    """20k rows with four steps: each step is cut where it steps."""
    at = [4000, 9000, 13000, 17000]
    assert _rows(vs.bocpd_cuts(_steps(20000, at, seed=3), NAMES, 200)) == at


def test_pruning_is_deterministic_on_ties():
    """Tied run probabilities keep the same runs every time (a stable sort, not a partition)."""
    x = np.zeros((400, len(NAMES)))
    first = vs.map_run_starts(x, 50.0)
    assert all(np.array_equal(first, vs.map_run_starts(x.copy(), 50.0)) for _ in range(3))


@pytest.mark.parametrize("x", [np.zeros(5), np.zeros((0, 3)), np.array([[0.0, np.nan]]), np.array([[np.inf]])])
def test_predictive_tables_refuse_a_wrong_matrix(x):
    """`_predictive_tables` takes only a finite 2-D matrix with a row; `map_run_starts` sanitises before it."""
    with pytest.raises(ValueError, match="finite 2-D"):
        vs._predictive_tables(x)


def test_a_one_dimensional_track_reads_as_one_row():
    """`map_run_starts` lifts a 1-D track to one row rather than failing."""
    assert np.array_equal(vs.map_run_starts(np.zeros(len(NAMES))), [0])
