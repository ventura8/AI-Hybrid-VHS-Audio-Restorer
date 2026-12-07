"""The control curves' "ear" binning (`two_pass_control_audibility`): each row classed by its hiss floor's excess over
the threshold in quiet at the ear's critical level, the same reading as the pause reading's margin."""

import numpy as np
import pytest

from modules import control_curves
from modules.ear import hiss_floor, hiss_pause
from tests.unit.test_tracked_print import _synthetic


def _floors(levels):
    """A timeline whose rows hold the hiss floor `levels` (dB) in every band, one level per 100 rows."""
    floor = np.repeat(np.asarray(levels, dtype=np.float64), 100)[:, np.newaxis] * np.ones((1, 3))
    return _synthetic(rows=len(floor), floor=floor)


def test_the_ear_margin_is_the_pause_readings_margin_row_by_row():
    timeline = _floors([-90.0, -60.0, -40.0])
    margin = control_curves.ear_margin(timeline)
    for row in (50, 150, 250):
        rel = timeline.rows["floor_db"][row] - (-20.0)
        assert margin[row] == pytest.approx(hiss_pause.hiss_margin(rel, timeline.centres))


def test_the_ear_classes_rise_with_the_floor(monkeypatch):
    monkeypatch.setattr(hiss_floor, "L_CRIT_DB", 86.8)
    timeline = _floors([-140.0, -60.0, -20.0])
    classes = control_curves.audibility_classes(timeline, "ear")
    assert classes[50] == "inaudible" and classes[250] == "loud"
    order = [control_curves.AUDIBILITY_CLASSES.index(name) for name in classes[::100]]
    assert order == sorted(order)


def test_the_ear_calls_audible_what_the_relative_binning_calls_inaudible(monkeypatch):
    """A floor 61 dB under the loud rows is "inaudible" relative, yet plays over the threshold at 86.8 dB SPL."""
    monkeypatch.setattr(hiss_floor, "L_CRIT_DB", 86.8)
    timeline = _floors([-81.0])
    assert control_curves.audibility_classes(timeline, "relative")[0] == "inaudible"
    assert control_curves.audibility_classes(timeline, "ear")[0] != "inaudible"


def test_edges_follow_the_margin(monkeypatch):
    timeline = _floors([-60.0] * 4)
    monkeypatch.setattr(control_curves, "ear_margin", lambda _t: np.repeat([-1.0, 20.0, 38.0, 45.0], 100))
    assert list(control_curves.audibility_classes(timeline, "ear")[::100]) == list(control_curves.AUDIBILITY_CLASSES)


def test_a_row_with_no_band_reads_the_floor_and_the_configured_binning_is_used(monkeypatch):
    floor = np.full((20, 3), np.nan)
    timeline = _synthetic(rows=20, floor=floor)
    margin = control_curves.ear_margin(timeline)
    assert np.all(margin == hiss_floor.L_CRIT_DB - hiss_pause.ONSET_CAP)
    monkeypatch.setattr(control_curves, "BINNING", "ear")
    assert set(control_curves.audibility_classes(timeline)) == {"inaudible"}


def test_the_ear_binning_is_a_no_op_at_the_zero_table(monkeypatch):
    monkeypatch.setattr(control_curves, "BINNING", "ear")
    calls = []
    monkeypatch.setattr(control_curves, "ear_margin", lambda t: calls.append(t))
    assert control_curves.curve(_floors([-60.0]), np.arange(100), "noise_bias", 1.0, control_curves.default_table()) is None
    assert not calls


def test_the_ear_binning_enters_the_digest_and_the_relative_one_keeps_it(monkeypatch):
    table = control_curves.default_table()
    relative = control_curves.digest(table, "relative")
    monkeypatch.setattr(control_curves, "BINNING", "relative")
    assert control_curves.digest(table) == relative
    assert control_curves.digest(table, "ear") != relative


def test_the_ear_edges_hold_the_threshold_and_the_measured_speech_tertiles():
    """0 dB is the threshold at the listener's level; 35 and 42 dB the Tata speech rows' tertiles (34.8, 41.3)."""
    assert control_curves.EAR_EDGES_DB == (0.0, 35.0, 42.0)
