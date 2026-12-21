"""Clicks, crackle and head-switching buzz of the defect map (modules/defect_impulses.py)."""

import numpy as np
import pytest

from modules import defect_impulses, defect_map
from tests.unit.defect_audio import RATE, SEEDS, column, fields, found, noise, recall, with_clicks, with_crackle, with_head_switching, write


def test_clicks_recall_and_no_false_alarms_over_ten_seeds(tmp_path):
    hits = total = false_alarms = 0
    for seed in SEEDS:
        audio, truth = with_clicks(seed)
        hits += recall(truth, found(tmp_path, audio, "click"), 8)
        total += len(truth)
        false_alarms += len(defect_map.build_defect_map(write(tmp_path, noise(seed), "clean.wav"), sha="s")["events"])
    assert hits / total >= 0.95
    assert false_alarms == 0


def test_click_severity_is_the_error_over_the_spread(tmp_path):
    audio, truth = with_clicks(3, count=5)
    clicks = found(tmp_path, audio, "click")
    assert min(event["severity"] for event in clicks) > defect_impulses.CLICK_THRESHOLD
    assert {event["channel"] for event in clicks} == {0}
    assert truth[0][0] - 8 <= clicks[0]["meta"]["peak"] <= truth[0][1] + 8


def _crackle_reading(tmp_path, seed):
    """(hits, impulses, whether the spans stay inside the crackle, the highest rate) for one seed."""
    audio, span, positions = with_crackle(seed)
    crackle = found(tmp_path, audio, "crackle")
    inside = (column(crackle, "start").min() >= span[0]) & (column(crackle, "end").max() <= span[1] + 32)
    return recall([(p, p + 32) for p in positions], crackle), len(positions), inside, column(crackle, "severity").max()


def test_crackle_spans_found_with_their_rate(tmp_path):
    hits, total, inside, rates = np.array([_crackle_reading(tmp_path, seed) for seed in SEEDS], dtype=np.float64).T
    assert hits.sum() / total.sum() >= 0.95
    assert np.all(inside)
    assert np.all((rates >= 4.0) & (rates <= 12.0))


def test_sparse_clicks_are_not_crackle():
    clicks = [{"start": int(s), "end": int(s) + 4, "severity": 20.0} for s in np.arange(0, 20 * RATE, 2 * RATE)]
    assert not defect_impulses.crackle_events(clicks, RATE, 20 * RATE, 0)
    assert not defect_impulses.crackle_events([], RATE, RATE, 0)


@pytest.mark.parametrize("field_hz", [50.0, 59.94])
def test_head_switching_bursts_read_as_buzz_at_the_field_rate(tmp_path, field_hz):
    for seed in SEEDS:
        audio = with_head_switching(seed, field_hz)
        buzz = found(tmp_path, audio, "buzz")
        assert fields(buzz[:1], "source", "field_hz") == [("head_switch", field_hz)]
        assert not found(tmp_path, audio, "crackle")


def test_field_rate_needs_a_train_and_takes_one_frame_intervals():
    assert defect_impulses.field_rate([0, 100], RATE) is None
    assert defect_impulses.field_rate(np.arange(0, RATE, RATE / 60.0).astype(int), RATE) == 59.94
    frames = np.arange(0, 2 * RATE, 2 * RATE / 50.0).astype(int)
    assert defect_impulses.field_rate(frames, RATE) == 50.0
    assert defect_impulses.field_rate(np.arange(0, RATE, RATE / 7.0).astype(int), RATE) is None


def test_levinson_recovers_an_ar_process():
    rng = np.random.default_rng(0)
    data = np.zeros(20000)
    excitation = rng.normal(size=20000)
    for n in range(2, 20000):
        data[n] = 1.3 * data[n - 1] - 0.6 * data[n - 2] + excitation[n]
    error = defect_impulses.prediction_error(data, order=2, frame=20000)
    assert np.std(error[100:]) == pytest.approx(1.0, rel=0.05)
    assert defect_impulses.local_sigma(np.zeros(3)).min() > 0.0


def test_a_click_at_the_file_start_has_no_history():
    samples = np.zeros(4096)
    samples[3] = 1.0
    assert not defect_impulses.click_events(samples, RATE, 0, (0, 4096), 0)
    later = defect_impulses.click_events(samples, RATE, 4096, (4096, 8192), 0)
    assert [event["start"] for event in later] == [4099]


def test_lag_batching_releases_fft_storage(monkeypatch):
    frames = np.random.default_rng(42).normal(size=(13, 512))
    expected = defect_impulses._frame_lags(frames, 24)
    monkeypatch.setattr(defect_impulses, "FFT_BATCH", 4)
    actual = defect_impulses._autocorrelation(frames, 24)
    assert actual.flags.owndata
    np.testing.assert_array_equal(actual, expected)
