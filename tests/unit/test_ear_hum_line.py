"""The ear's audible-hum reading (`modules/ear/hum_line.py`): a steady mains line over ISO 226 at the critical level."""

import numpy as np
import pytest

from modules.ear import hiss_floor, hum_line
from scripts.restoration_quality import gates as g
from scripts.restoration_quality import scorecard
from tests.unit.hum_line_audio import RATE, programme


def test_iso226_reads_the_table_and_interpolates_on_log_frequency():
    """ISO 226 at a table point, between two, and clamped above 250 Hz."""
    assert hum_line.iso226_threshold_db(50.0) == pytest.approx(44.0)
    assert 22.1 < hum_line.iso226_threshold_db(110.0) < 26.5
    assert hum_line.iso226_threshold_db(1000.0) == pytest.approx(11.4)


def test_a_loud_steady_line_is_audible_and_measured_off_grid():
    """A steady 50.6 Hz line clears ISO 226 and is read at its measured frequency."""
    lines = hum_line.side_lines(programme(40, 50.6, -30.0), RATE)
    margin, line_hz = hum_line.side_margin(lines)
    assert margin > 5.0
    assert line_hz == pytest.approx(50.6, abs=0.5)


def test_a_quiet_line_or_none_reads_under_the_threshold():
    """A line far under ISO 226, or no line at all, reads a negative margin."""
    quiet, _ = hum_line.side_margin(hum_line.side_lines(programme(40, 50.0, -95.0), RATE))
    clean, _ = hum_line.side_margin(hum_line.side_lines(programme(40), RATE))
    assert quiet < 0.0
    assert clean < 0.0


def test_unconfirmed_families_report_no_frequency():
    """An all-floor score has a margin but no winning frequency."""
    clean = programme(40)
    entries = hum_line.hum_entries(clean, clean, RATE)
    assert entries["dsp.hum_line_margin_db"]["source"] == hum_line.MARGIN_FLOOR_DB
    assert entries["meta.hum_line_hz"] == {"source": None, "output": None}


def test_silent_or_short_sides_read_nothing():
    """Digital silence and a side shorter than one stretch read no line."""
    assert not hum_line.side_lines(np.zeros(RATE * 10), RATE)
    assert not hum_line.side_lines(programme(1), RATE)
    assert hum_line.side_margin({}) == (None, None)


def test_the_entries_pair_source_and_output_one_sided():
    """The file entries carry both sides, the delta and the one-sided excess."""
    entries = hum_line.hum_entries(programme(30, 60.0, -30.0), programme(30, seed=1), RATE)
    margin = entries["dsp.hum_line_margin_db"]
    assert margin["source"] > 0.0 > margin["output"]
    assert margin["delta"] == pytest.approx(margin["output"] - margin["source"])
    excess = entries["dsp.hum_line_excess_db"]
    assert excess["output"] == 0.0
    assert excess["source"] == pytest.approx(margin["source"])
    assert entries["meta.hum_line_hz"]["source"] == pytest.approx(60.0, abs=0.5)


def test_a_silent_side_leaves_the_delta_empty():
    """A side with no reading leaves its value and the delta None."""
    entries = hum_line.hum_entries(programme(30, 50.0, -30.0), np.zeros(RATE * 30), RATE)
    assert entries["dsp.hum_line_margin_db"]["output"] is None
    assert entries["dsp.hum_line_margin_db"]["delta"] is None


def test_the_level_follows_the_critical_playback_level(monkeypatch):
    """Raising the critical level raises every margin by as much."""
    signal = programme(30, 50.0, -30.0)
    base, _ = hum_line.side_margin(hum_line.side_lines(signal, RATE))
    monkeypatch.setattr(hiss_floor, "L_CRIT_DB", hiss_floor.L_CRIT_DB + 10.0)
    raised, _ = hum_line.side_margin(hum_line.side_lines(signal, RATE))
    assert raised - base == pytest.approx(10.0, abs=0.01)


def test_the_flag_is_reported_only_and_in_no_grid():
    """`listener.hum` is soft, the reading is registered, and no v4 grid reads it."""
    gate = g.GATES["listener.hum"]
    assert (gate.metric, gate.op, gate.threshold, gate.severity) == ("dsp.hum_line_margin_db", "<=", 0.0, g.SOFT)
    assert "dsp.hum_line_excess_db" in scorecard.METRICS
    for grid in ("gold_v4.yaml", "music_v4.yaml"):
        text = (hum_line.__file__.rsplit("modules", 1)[0] + "scripts/tune_grids/" + grid).replace("\\", "/")
        with open(text, encoding="utf-8") as handle:
            assert "hum_line" not in handle.read()
