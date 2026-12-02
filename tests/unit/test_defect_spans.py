"""Hum, CRT whistle, buzz and wow of the defect map (modules/defect_spans.py)."""

import numpy as np
import pytest

from modules import defect_spans
from modules.vhs_analysis import Analysis
from tests.unit.defect_audio import RATE, SEEDS, fields, found, hum, noise, whine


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


@pytest.mark.parametrize("seed", SEEDS)
def test_whistle_and_wow_off_the_line_tone(tmp_path, seed):
    line = (15625.0, 15734.0)[seed % 2]
    steady = whine(seed, line)
    assert fields(found(tmp_path, steady, "whistle"), "line_hz") == [(line,)]
    assert not found(tmp_path, steady, "wow")
    assert fields(found(tmp_path, whine(seed, line, 0.005), "wow"), "severity") == [(pytest.approx(6.5, abs=2.5),)]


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
