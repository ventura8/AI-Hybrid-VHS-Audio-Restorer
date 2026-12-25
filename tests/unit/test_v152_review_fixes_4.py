"""v1.5.2 review fixes, round 4: the linear cap needs the tracked print, reads its rows once and guarded, and leaves
the repair group maps' digest (the neural cache's key) as it was."""

from unittest import mock

import numpy as np

from modules import analysis_timeline, config, defect_map, event_repair, reference_suppress

RATE = 44100
HOP = 4410
CENTRES = np.geomspace(60.0, 20000.0, 40)


def test_the_cap_without_the_tracked_print_is_off_with_a_warning(capsys):
    assert config._linear_hiss_cap(True, False) is False
    assert "needs two_pass_tracked_print" in capsys.readouterr().out


def test_the_cap_with_the_tracked_print_is_on_and_off_stays_off(capsys):
    assert config._linear_hiss_cap(True, True) is True
    assert config._linear_hiss_cap(False, True) is False
    assert config._linear_hiss_cap(False, False) is False
    assert not capsys.readouterr().out


def _timeline(columns, rows=20):
    return analysis_timeline.Timeline(RATE, HOP, columns, CENTRES, np.zeros(0), [(0, rows * HOP, 0)])


def test_a_timeline_without_floor_rows_has_no_cap(monkeypatch):
    monkeypatch.setattr(reference_suppress, "TWO_PASS_LINEAR_HISS_CAP", True)
    timeline = _timeline({"level_db": np.full(20, -20.0)})
    assert reference_suppress.linear_cap(timeline, np.arange(20), (RATE, 1025)) is None


def test_the_linear_rows_are_read_once_per_timeline(monkeypatch):
    monkeypatch.setattr(reference_suppress, "TWO_PASS_LINEAR_HISS_CAP", True)
    timeline = _timeline({"level_db": np.full(20, -20.0), "floor_db": np.full((20, len(CENTRES)), -80.0)})
    with mock.patch.object(analysis_timeline, "linear_rows", return_value=np.zeros(20, dtype=bool)) as read:
        for _ in range(3):
            assert reference_suppress.linear_cap(timeline, np.arange(20), (RATE, 1025)) is None
    assert read.call_count == 1


def _group_maps(monkeypatch, cap, kinds=event_repair.REPAIR_KINDS):
    monkeypatch.setattr(defect_map.cfg, "TWO_PASS_LINEAR_HISS_CAP", cap)
    events = [{"type": "click", "start": 10, "end": 20, "channel": None, "severity": 1.0}]
    events += [{"type": "linear", "start": 30, "end": 90, "channel": None, "severity": 3.0}]
    document = defect_map._map(RATE, "sha", events)
    return event_repair.group_map(document, [(0, 100, 0)], RATE, kinds)


def test_the_cap_leaves_a_repair_group_map_as_it_was(monkeypatch):
    off, on = _group_maps(monkeypatch, False), _group_maps(monkeypatch, True)
    assert on == off
    assert event_repair.REPAIR_SETTINGS not in on


def test_a_group_map_with_linear_events_keeps_the_full_digest(monkeypatch):
    kinds = event_repair.REPAIR_KINDS | {"linear"}
    off, on = _group_maps(monkeypatch, False, kinds), _group_maps(monkeypatch, True, kinds)
    assert on["settings"] != off["settings"]
    assert on["settings"] == defect_map.settings_digest(linear=True)
    assert event_repair.REPAIR_SETTINGS not in on


def test_the_map_s_own_digest_still_folds_in_the_linear_detector(monkeypatch):
    monkeypatch.setattr(defect_map.cfg, "TWO_PASS_LINEAR_HISS_CAP", True)
    document = defect_map._map(RATE, "sha", [])
    assert document["settings"] != document[event_repair.REPAIR_SETTINGS] == defect_map.settings_digest(linear=False)
