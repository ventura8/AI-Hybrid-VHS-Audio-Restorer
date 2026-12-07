"""The second gap-repair review: `band_solve` keeps every equation, the cap counts only nearby damage, and gaps on
every channel join the one-channel gaps they reach."""

import logging

import numpy as np
import pytest
import scipy.linalg
import scipy.signal

from modules import event_plan, gap_solve

ORDER = 16


def _signal():
    rng = np.random.default_rng(1)
    return scipy.signal.lfilter([1.0], [1.0, -1.6, 0.8], rng.standard_normal(4000))


def _full_least_squares(samples, coefficients, unknown):
    """The prediction error over the whole signal minimised over `unknown`."""
    count, order = len(samples), len(coefficients) - 1
    system = scipy.linalg.toeplitz(np.r_[coefficients, np.zeros(count - order - 1)], np.r_[coefficients[0], np.zeros(count - 1)])
    known = np.setdiff1d(np.arange(count), unknown)
    return np.linalg.lstsq(system[:, unknown], -system[:, known] @ samples[known], rcond=None)[0]


@pytest.mark.parametrize("offset", [0, 1, 3, 8, 15, 30, 45])
def test_band_solve_matches_the_full_least_squares_solve_wherever_the_damage_sits(offset):
    samples = _signal()
    coefficients = gap_solve.burg(samples, ORDER)
    start, stop = 2000, 2040
    exclude = np.zeros(len(samples), dtype=bool)
    exclude[slice(start - ORDER + offset, start - ORDER + offset + 3)] = True
    exclude[start:stop] = False
    unknown = np.union1d(np.arange(start, stop), np.flatnonzero(exclude))
    expected = _full_least_squares(samples, coefficients, unknown)[np.isin(unknown, np.arange(start, stop))]
    window = samples.copy()
    assert gap_solve.band_solve(window, (start, stop), coefficients, exclude)
    assert np.max(np.abs(window[start:stop] - expected)) < 1e-5


def test_band_solve_refuses_when_the_widened_window_leaves_the_file():
    samples = _signal()
    exclude = np.zeros(len(samples), dtype=bool)
    exclude[2] = True
    assert not gap_solve.band_solve(samples.copy(), (ORDER + 2, ORDER + 6), gap_solve.burg(samples, ORDER), exclude)


def test_far_damage_does_not_count_against_the_cap():
    samples = np.tile(_signal(), 5)
    coefficients = gap_solve.burg(samples, ORDER)
    exclude = np.zeros(len(samples), dtype=bool)
    exclude[100:5000] = True
    exclude[9990] = True
    calls = []
    gap_solve.solve(samples.copy(), (10000, 10040), coefficients, exclude, lambda *args: calls.append(args) or True)
    assert gap_solve.band_count(exclude, (10000, 10040), ORDER) == 41
    assert not calls


def test_a_fall_back_to_the_plain_solve_is_logged(monkeypatch, caplog):
    samples = _signal()
    exclude = np.zeros(len(samples), dtype=bool)
    exclude[1990] = True
    monkeypatch.setattr(gap_solve, "BAND_SOLVE_MAX", 10)
    calls = []
    with caplog.at_level(logging.DEBUG, logger=gap_solve.__name__):
        gap_solve.solve(samples.copy(), (2000, 2040), gap_solve.burg(samples, ORDER), exclude, lambda *args: calls.append(1) or True)
    assert calls == [1]
    assert "fell back" in caplog.text


def _dropout(channel):
    return {"type": "dropout", "channel": channel}


def test_an_all_channel_gap_joins_a_one_channel_gap_it_overlaps():
    merged = event_plan.merged_gaps([(_dropout(None), 100, 200), (_dropout(0), 150, 300)], 48000, lambda event: 0)
    assert [(item[0]["channel"], item[1], item[2]) for item in merged] == [(None, 100, 300)]


def test_an_all_channel_gap_joins_every_channel_it_reaches():
    gaps = [(_dropout(0), 100, 200), (_dropout(1), 120, 180), (_dropout(None), 190, 250), (_dropout(1), 900, 950)]
    merged = event_plan.merged_gaps(gaps, 48000, lambda event: 0)
    assert [(item[0]["channel"], item[1], item[2]) for item in merged] == [(None, 100, 250), (1, 900, 950)]


def test_a_one_channel_gap_away_from_an_all_channel_gap_stays_apart():
    merged = event_plan.merged_gaps([(_dropout(None), 100, 200), (_dropout(0), 1000, 1100)], 48000, lambda event: 0)
    assert len(merged) == 2


def test_ties_keep_their_input_order():
    gaps = [(_dropout(0), 100, 110), (_dropout(1), 100, 120)]
    merged = event_plan.merged_gaps(gaps, 48000, lambda event: 0)
    assert [item[0]["channel"] for item in merged] == [0, 1]
