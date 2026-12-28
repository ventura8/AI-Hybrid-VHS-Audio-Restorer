"""A whole-tape region candidate builds its maps and timeline from its own overrides (two-pass v2's planned render)."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from modules import config as cfg
from modules import two_pass
from modules import two_pass_maps as maps
from modules import two_pass_presets as presets
from modules import two_pass_switch as switch

CLICK = {"type": "click", "start": 10, "end": 20}


@pytest.fixture(name="tape")
def _tape(tmp_path):
    path = tmp_path / "tape.wav"
    sf.write(path, np.zeros((8000, 2)), 8000)
    return path


def test_overrides_reach_the_switches_only_inside_the_block_and_thread(monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_WHOLE_REPAIR", False)
    seen = []
    with maps.overriding({"two_pass_whole_repair": True}):
        assert maps.whole_kinds()
        other = threading.Thread(target=lambda: seen.append(maps.whole_kinds()))
        other.start()
        other.join()
    assert seen == [()]
    assert maps.whole_kinds() == ()


def test_pass_one_writes_the_map_for_a_candidate_that_reads_it(monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_PRESETS", presets.default_presets())
    monkeypatch.setattr(cfg, "TWO_PASS_REGION_CANDIDATES", ["cathar", "planned_cathar"])
    monkeypatch.setattr(maps.defect_map, "defect_map_for", lambda *_args: "map")
    monkeypatch.setattr(cfg, "TWO_PASS_GATE_DEFECTS", False)
    monkeypatch.setattr(cfg, "TWO_PASS_REGION_SELECT", False)
    assert maps.write_defect_map("tape", "work", None) is None
    monkeypatch.setattr(cfg, "TWO_PASS_REGION_SELECT", True)
    assert maps.write_defect_map("tape", "work", None) == "map"
    monkeypatch.setattr(cfg, "TWO_PASS_REGION_CANDIDATES", ["cathar", "apl_v10"])
    assert maps.write_defect_map("tape", "work", None) is None


def _events(found):
    return (found or {}).get("events") or []


def _pieces_map(_folder, pieces, rate, kinds):
    return {"events": [CLICK], "kinds": sorted(kinds), "rate": rate, "pieces": pieces}


def _capture_child(calls):
    def run_child(_source, where, _engine, strategy, *_rest):
        calls["strategy"] = strategy
        return where

    return run_child


def _capture_timeline(calls):
    def write(render_dir, base, pieces, warp):
        calls["timeline"] = (render_dir, base, pieces, warp)

    return write


def _planned_overrides(name):
    return {**presets.default_presets()[name]["overrides"], "two_pass_tracked_print": True}


def _stub_planned_render(monkeypatch, calls, engine, incumbent_engine):
    monkeypatch.setattr(maps, "_pieces_map", _pieces_map)
    monkeypatch.setattr(maps.event_repair, "repair_events", _events)
    monkeypatch.setattr(maps, "write_analysis_timeline", _capture_timeline(calls))
    monkeypatch.setattr(switch.presets, "run_child", _capture_child(calls))
    monkeypatch.setattr(switch, "_model_stamp", lambda *_args: ())
    if engine != incumbent_engine:
        monkeypatch.setattr(two_pass, "_scan", lambda *_args: {"hum": 50})


def _render_planned(tape, tmp_path, monkeypatch, name, engine, incumbent_engine):
    calls = {}
    _stub_planned_render(monkeypatch, calls, engine, incumbent_engine)
    incumbent = SimpleNamespace(engine=incumbent_engine, strategy={"hum": 50})
    where = tmp_path / "two_pass" / f"region_{name}"
    path = switch._render_alternate(tape, where, incumbent, (engine, _planned_overrides(name), 1.0))
    return path, calls, incumbent, where


def test_planned_apl_render_returns_its_folder(tape, tmp_path, monkeypatch):
    path, _calls, _incumbent, where = _render_planned(tape, tmp_path, monkeypatch, "planned_apl", presets.APL, presets.APL)
    assert path == where


def test_a_repairing_preset_carries_the_tape_defect_map(tape, tmp_path, monkeypatch):
    _path, calls, _incumbent, _where = _render_planned(tape, tmp_path, monkeypatch, "planned_cathar", presets.CATHAR, presets.CATHAR)
    carried = calls["strategy"]["defect_map"]
    assert carried["events"] == [CLICK]
    assert "click" in carried["kinds"]


def test_planned_apl_repairs_nothing_and_notches_as_the_safe_version(tape, tmp_path, monkeypatch):
    _path, calls, _incumbent, _where = _render_planned(tape, tmp_path, monkeypatch, "planned_apl", presets.APL, presets.APL)
    assert calls["strategy"] == {"hum": 50}


def test_planned_apl_writes_the_timeline_from_its_own_overrides(tape, tmp_path, monkeypatch):
    _path, calls, _incumbent, where = _render_planned(tape, tmp_path, monkeypatch, "planned_apl", presets.APL, presets.APL)
    assert calls["timeline"] == (where, tmp_path, [(0, 8000, 0)], None)


def test_planned_apl_leaves_the_incumbent_strategy_without_maps(tape, tmp_path, monkeypatch):
    _path, _calls, incumbent, _where = _render_planned(tape, tmp_path, monkeypatch, "planned_apl", presets.APL, presets.APL)
    assert incumbent.strategy == {"hum": 50}


def test_planned_cathar_carries_maps_from_its_own_overrides(tape, tmp_path, monkeypatch):
    _path, calls, incumbent, _where = _render_planned(tape, tmp_path, monkeypatch, "planned_cathar", presets.CATHAR, presets.APL)
    carried = calls["strategy"]["defect_map"]
    assert carried["events"] == [CLICK]
    assert maps.notch_spans.MAP_KEY in calls["strategy"]
    assert incumbent.strategy == {"hum": 50}


def test_a_candidate_without_the_planned_keys_keeps_its_strategy(tape, tmp_path, monkeypatch):
    calls = {}
    monkeypatch.setattr(switch.presets, "run_child", _capture_child(calls))
    monkeypatch.setattr(switch, "_model_stamp", lambda *_args: ())
    incumbent = SimpleNamespace(engine=presets.APL, strategy={"hum": 50})
    switch._render_alternate(tape, tmp_path / "two_pass" / "region_apl_v10", incumbent, (presets.APL, {"linear_air_gain_db": 0.0}, 1.0))
    assert calls["strategy"] == {"hum": 50}


def test_the_incumbent_maps_stay_off_when_only_the_candidate_asks(tape, tmp_path, monkeypatch):
    monkeypatch.setattr(maps, "_pieces_map", _pieces_map)
    monkeypatch.setattr(maps.event_repair, "repair_events", _events)
    folder = tmp_path / "two_pass"
    folder.mkdir()
    assert maps.with_tape_maps(folder, tape, {"hum": 50}) == {"hum": 50}
