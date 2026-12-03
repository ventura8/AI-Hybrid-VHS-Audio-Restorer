"""Hum, CRT whistle, buzz and wow of the defect map (modules/defect_spans.py)."""

import numpy as np
import pytest

from modules import defect_spans
from modules.vhs_analysis import Analysis
from tests.unit.defect_audio import RATE, SEEDS, emi_buzz, fields, found, hum, noise, whine


def test_hum_found_with_its_family_and_not_on_clean_noise(tmp_path):
    for seed in SEEDS:
        base = 50.0 if seed % 2 else 60.0
        events = found(tmp_path, hum(seed, base), "hum")
        assert fields(events, "start", "end", "mains_hz") == [(0, 12 * RATE, base)]
        assert events[0]["severity"] >= defect_spans.THRESHOLDS["hum"]


def test_comb_buzz_on_the_field_rate_past_the_hum_harmonics(tmp_path):
    buzz = found(tmp_path, hum(1, 59.94, harmonics=60, level=0.02), "buzz")
    assert fields(buzz[:1], "field_hz") == [(59.94,)]
    assert buzz[0]["severity"] >= defect_spans.BUZZ_PRESENT_DB
    assert defect_spans.buzz_reading(np.zeros(100), RATE) == (0.0, 0.0)


@pytest.mark.parametrize("base", [50.0, 60.0])
def test_a_drifting_emi_buzz_under_the_hiss_is_found(tmp_path, base):
    assert fields(found(tmp_path, emi_buzz(3, base), "buzz"), "start", "end") == [(0, 12 * RATE)]


@pytest.mark.parametrize("seed", SEEDS)
def test_no_buzz_on_clean_noise(tmp_path, seed):
    assert not found(tmp_path, noise(seed), "buzz")


def test_comb_on_a_band_too_narrow_for_its_harmonics():
    assert defect_spans._comb_excess_db(np.linspace(0.0, 300.0, 100), np.ones(100), 50.0) == 0.0


@pytest.mark.parametrize("seed", SEEDS)
def test_whistle_and_wow_off_the_line_tone(tmp_path, seed):
    line = (15625.0, 15734.0)[seed % 2]
    steady = whine(seed, line)
    assert fields(found(tmp_path, steady, "whistle"), "line_hz") == [(line,)]
    assert not found(tmp_path, steady, "wow")
    assert fields(found(tmp_path, whine(seed, line, 0.015), "wow"), "severity") == [(pytest.approx(25.0, abs=10.0),)]


@pytest.mark.parametrize("seed", SEEDS)
def test_a_healthy_linear_track_reads_no_wow(tmp_path, seed):
    """0.4 % RMS (the SLP figure; 0.55 % peak at 0.6 Hz with 0.1 % at 8 Hz) on a steady line tone."""
    linear = whine(seed, (15625.0, 15734.0)[seed % 2], 0.0055, flutter=0.001)
    assert found(tmp_path, linear, "whistle")
    assert not found(tmp_path, linear, "wow")


def test_wow_needs_a_whine_and_a_fast_enough_rate():
    assert defect_spans.wow_reading(np.zeros(1000), RATE) == (0.0, 0.0)
    assert defect_spans.wow_reading(np.zeros(4 * RATE), 22050) == (0.0, 0.0)
    assert defect_spans.wow_reading(noise(1, 4.0)[:, 0], RATE) == (0.0, 0.0)
    assert defect_spans.whistle_reading(np.zeros(100), 8000) == (0.0, 0.0)


def test_hum_from_pass_one_rows(tmp_path):
    rows = {"hum_db": np.full(120, 9.0), "hum_hz": np.full(120, 60.0)}
    analysis = Analysis(RATE, RATE // 10, 1, np.zeros(1), rows)
    assert fields(found(tmp_path, noise(2), "hum", analysis), "mains_hz", "severity") == [(60.0, 9.0)]
    empty = Analysis(RATE, RATE // 10, 1, np.zeros(1), {"hum_db": np.zeros(0), "hum_hz": np.zeros(0)})
    assert defect_spans.hum_from_analysis(empty, 0, RATE) == (0.0, 0.0)


def _reading(start, level, hz):
    return {"start": start, "stop": start + 10, "hum": (level, hz), "whistle": (level, 15625.0)}


def test_span_events_split_on_family_and_gaps_and_hum_must_persist():
    levels = [(9.0, 50.0), (12.0, 50.0), (9.0, 60.0), (9.0, 60.0), (0.0, 60.0), (9.0, 60.0), (9.0, 50.0)]
    readings = [_reading(10 * i, level, hz) for i, (level, hz) in enumerate(levels)]
    hum_events = defect_spans.span_events(readings, "hum")
    assert fields(hum_events, "start", "end", "severity", "mains_hz") == [(0, 20, 12.0, 50.0), (20, 40, 9.0, 60.0)]
    assert fields(defect_spans.span_events(readings, "whistle"), "start", "end") == [(0, 40), (50, 70)]


def _swept_line(level, hiss=0.003, wow_percent=2.0, seconds=4.0):
    """A 15625 Hz line swept by a 0.5 Hz wow of `wow_percent` peak over white `hiss`, plus a loud 1 kHz programme."""
    t = np.arange(int(seconds * RATE)) / RATE
    hz = 15625.0 * (1.0 + wow_percent / 100.0 * np.sin(2.0 * np.pi * 0.5 * t))
    tone = level * np.sin(2.0 * np.pi * np.cumsum(hz) / RATE)
    floor = hiss * np.random.default_rng(7).standard_normal(len(t))
    return tone + floor + 0.3 * np.sin(2.0 * np.pi * 1000.0 * t)


def test_a_drifting_line_gates_wow_past_a_smeared_whistle():
    """A 1.4 % RMS wow smears the whistle's Welch peak under its present line; the tracked whine still reads it."""
    span = _swept_line(0.01)
    assert defect_spans.whistle_reading(span, RATE)[0] < defect_spans.WHISTLE_PRESENT_DB
    assert defect_spans.tracked_whistle_db(span, RATE) >= defect_spans.WOW_TRACKED_PRESENT_DB
    readings = defect_spans.span_readings(span, RATE, 0)
    assert readings["wow"][0] >= defect_spans.WOW_MIN_CENTS
    assert readings["whistle"] == defect_spans.whistle_reading(span, RATE)


def test_the_tracked_whine_reads_no_noise_and_no_empty_band():
    """Hiss alone stays under the present line, and a band under the floor reads 0."""
    assert defect_spans.tracked_whistle_db(_swept_line(0.0), RATE) < defect_spans.WOW_TRACKED_PRESENT_DB
    assert defect_spans.tracked_whistle_db(_swept_line(0.0, hiss=1e-6), RATE) == 0.0
    assert defect_spans.span_readings(_swept_line(0.0), RATE, 0)["wow"] == (0.0, 0.0)


def test_the_tracked_whine_needs_a_long_span_and_a_fast_rate():
    """Too short a span, or a rate whose Nyquist sits under the band and its neighbourhood, reads 0."""
    assert defect_spans.tracked_whistle_db(np.zeros(1000), RATE) == 0.0
    assert defect_spans.tracked_whistle_db(np.zeros(4 * RATE), 32000) == 0.0


def test_a_nan_whistle_reading_is_zero(monkeypatch):
    """`whistle_line_db` NaN (or None) reads 0, never NaN, so the max over the line rates stays finite."""
    readings = iter([float("nan"), None])
    monkeypatch.setattr(defect_spans.dsp_metrics, "whistle_line_db", lambda *_args: next(readings))
    excess, _line = defect_spans.whistle_reading(np.zeros(4000), 44100)
    assert excess == 0.0
