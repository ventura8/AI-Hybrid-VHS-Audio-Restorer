"""The second gap-repair review: `band_solve` keeps every equation, the cap counts only nearby damage, and gaps on
every channel join the one-channel gaps they reach, on those channels only."""

import logging

import numpy as np
import pytest
import scipy.linalg
import scipy.signal

from modules import event_plan, event_repair, gap_solve

ORDER = 16


def _signal():
    rng = np.random.default_rng(1)
    return scipy.signal.lfilter([1.0], [1.0, -1.6, 0.8], rng.standard_normal(4000))


def _full_least_squares(samples, coefficients, unknown, first=0):
    """The prediction error over the whole signal minimised over `unknown` (its equations from `first` on; the order
    as `first` leaves out those that would read before the signal's start)."""
    count, order = len(samples), len(coefficients) - 1
    system = scipy.linalg.toeplitz(np.r_[coefficients, np.zeros(count - order - 1)], np.r_[coefficients[0], np.zeros(count - 1)])
    known = np.setdiff1d(np.arange(count), unknown)
    system = system[first:]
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


def test_band_solve_near_the_file_end_drops_only_the_equations_it_cannot_form():
    samples = _signal()
    coefficients = gap_solve.burg(samples, ORDER)
    exclude = np.zeros(len(samples), dtype=bool)
    exclude[3990] = True
    span = (3950, 3960)
    unknown = gap_solve.band_unknowns(exclude, span, ORDER)
    expected = _full_least_squares(samples, coefficients, unknown, ORDER)[np.isin(unknown, np.arange(*span))]
    window = samples.copy()
    assert gap_solve.band_solve(window, span, coefficients, exclude)
    assert np.max(np.abs(window[slice(*span)] - expected)) < 1e-4


def test_damage_past_the_band_joins_the_unknowns_until_none_is_left():
    samples = _signal()
    coefficients = gap_solve.burg(samples, ORDER)
    exclude = np.zeros(len(samples), dtype=bool)
    exclude[[1990, 1980, 1970, 2050, 3000]] = True
    unknown = gap_solve.band_unknowns(exclude, (2000, 2040), ORDER)
    assert set(np.flatnonzero(exclude)) & set(unknown.tolist()) == {1970, 1980, 1990, 2050}
    expected = _full_least_squares(samples, coefficients, unknown)[np.isin(unknown, np.arange(2000, 2040))]
    window = samples.copy()
    assert gap_solve.band_solve(window, (2000, 2040), coefficients, exclude)
    assert np.max(np.abs(window[2000:2040] - expected)) < 1e-5


def test_an_unsolvable_band_system_is_refused(monkeypatch):
    samples = _signal()
    monkeypatch.setattr(scipy.linalg, "solve", lambda *args, **kwargs: (_ for _ in ()).throw(np.linalg.LinAlgError()))
    exclude = np.zeros(len(samples), dtype=bool)
    exclude[1990] = True
    assert not gap_solve.band_solve(samples.copy(), (2000, 2040), gap_solve.burg(samples, ORDER), exclude)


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


def _spans(merged):
    return [(item[0]["channel"], item[1], item[2]) for item in merged]


def test_an_all_channel_gap_grows_only_the_channel_it_joins():
    merged = event_plan.merged_gaps([(_dropout(None), 100, 200), (_dropout(0), 150, 300)], 48000, lambda event: 0, 2)
    assert _spans(merged) == [(0, 100, 300), (1, 100, 200)]


def test_an_all_channel_gap_joins_each_channel_on_its_own():
    gaps = [(_dropout(0), 100, 200), (_dropout(1), 120, 180), (_dropout(None), 190, 250), (_dropout(1), 900, 950)]
    merged = event_plan.merged_gaps(gaps, 48000, lambda event: 0, 2)
    assert _spans(merged) == [(0, 100, 250), (1, 120, 250), (1, 900, 950)]


def test_all_channel_gaps_joined_only_with_each_other_stay_one_gap():
    gaps = [(_dropout(None), 100, 200), (_dropout(None), 200, 300), (_dropout(0), 5000, 5100)]
    assert _spans(event_plan.merged_gaps(gaps, 48000, lambda event: 0, 2)) == [(None, 100, 300), (0, 5000, 5100)]
    assert _spans(event_plan.merged_gaps(gaps[:2], 48000, lambda event: 0, 1)) == [(None, 100, 300)]


def _click(channel, start, stop):
    return {"type": "click", "channel": channel}, start, stop


@pytest.mark.parametrize(
    "gaps",
    [
        [_click(0, 100, 110), _click(None, 110, 120), _click(1, 120, 130)],
        [_click(0, 100, 110), _click(1, 105, 140), _click(None, 140, 150), _click(0, 150, 160)],
        [_click(0, 150, 160), _click(None, 140, 150), _click(1, 105, 140), _click(0, 100, 110)],
    ],
)
def test_the_joining_is_a_fixpoint_whatever_the_order(gaps):
    merged = event_plan.merged_gaps(gaps, 48000, lambda event: 0, 2)
    assert _spans(merged) == _spans(event_plan.merged_gaps(gaps[::-1], 48000, lambda event: 0, 2))
    for channel in (0, 1):
        assert _disjoint(_channel_spans(merged, channel))


def _channel_spans(merged, channel):
    return sorted((start, stop) for event, start, stop in merged if event["channel"] == channel)


def _disjoint(spans):
    return all(earlier[1] < later[0] for earlier, later in zip(spans, spans[1:]))


def test_a_click_between_two_dropouts_joins_both():
    gaps = [(_dropout(0), 0, 100), _click(0, 120, 125), (_dropout(0), 200, 300)]
    assert _spans(event_plan.merged_gaps(gaps, 48000, lambda event: 0, 1)) == [(0, 0, 300)]


def test_ties_keep_their_input_order():
    gaps = [(_dropout(0), 100, 110), (_dropout(1), 100, 120)]
    merged = event_plan.merged_gaps(gaps, 48000, lambda event: 0, 2)
    assert [item[0]["channel"] for item in merged] == [0, 1]


def _two_channels():
    times = np.arange(48000) / 48000.0
    channels = []
    for seed in (1, 2):
        rng = np.random.default_rng(seed)
        tones = sum(rng.uniform(0.05, 0.2) * np.sin(2 * np.pi * freq * times + rng.uniform(0, 6)) for freq in rng.uniform(150, 4000, 12))
        channels.append(tones + 0.01 * rng.standard_normal(len(times)))
    return np.stack(channels, 1).astype(np.float32)


def test_an_all_channel_click_inside_a_one_channel_dropout_leaves_the_clean_channel_clean():
    clean = _two_channels()
    damaged = clean.copy()
    damaged[10000:10960, 0] = 0.0
    damaged[10480:10483] = 0.0
    events = [
        {"type": "dropout", "channel": 0, "start": 10000, "end": 10960, "severity": 0.9},
        {"type": "click", "channel": None, "start": 10480, "end": 10483, "severity": 0.2},
    ]
    out, _ = event_repair.repair_array(damaged, 48000, {"version": 2, "sample_rate": 48000, "events": events})
    error = out[10000:10960, 1] - clean[10000:10960, 1]
    assert 10.0 * np.log10(np.sum(clean[10000:10960, 1] ** 2) / np.sum(error**2)) >= 60.0
    assert int(np.sum(np.abs(out[:, 1] - clean[:, 1]) > 1e-6)) <= 3
