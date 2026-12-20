"""A whole-tape region candidate builds its maps and timeline from its own overrides (two-pass v2's planned render)."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from modules import config as cfg
from modules import two_pass_maps as maps
from modules import two_pass_presets as presets
from modules import two_pass_switch as switch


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
    assert seen == [()] and maps.whole_kinds() == ()


def test_pass_one_writes_the_map_for_a_candidate_that_reads_it(monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_PRESETS", presets.default_presets())
    monkeypatch.setattr(cfg, "TWO_PASS_REGION_CANDIDATES", ["cathar", "planned_apl"])
    monkeypatch.setattr(maps.defect_map, "defect_map_for", lambda *_args: "map")
    monkeypatch.setattr(cfg, "TWO_PASS_REGION_SELECT", False)
    assert maps.write_defect_map("tape", "work", None) is None
    monkeypatch.setattr(cfg, "TWO_PASS_REGION_SELECT", True)
    assert maps.write_defect_map("tape", "work", None) == "map"
    monkeypatch.setattr(cfg, "TWO_PASS_REGION_CANDIDATES", ["cathar", "apl_v10"])
    assert maps.write_defect_map("tape", "work", None) is None


def _events(found):
    return (found or {}).get("events") or []


def test_the_planned_candidate_renders_with_the_tape_map_and_timeline(tape, tmp_path, monkeypatch):
    event = {"type": "click", "start": 10, "end": 20}
    calls = {}
    monkeypatch.setattr(
        maps,
        "_pieces_map",
        lambda _folder, pieces, rate, kinds: {"events": [event], "kinds": sorted(kinds), "rate": rate, "pieces": pieces},
    )
    monkeypatch.setattr(maps.event_repair, "repair_events", _events)
    monkeypatch.setattr(
        maps, "write_analysis_timeline", lambda render_dir, base, pieces, warp: calls.update(timeline=(render_dir, base, pieces, warp))
    )
    monkeypatch.setattr(
        switch.presets, "run_child", lambda source, where, engine, strategy, overlay, cache: calls.update(strategy=strategy) or where
    )
    monkeypatch.setattr(switch, "_model_stamp", lambda *_args: ())
    incumbent = SimpleNamespace(engine=presets.APL, strategy={"hum": 50})
    where = tmp_path / "two_pass" / "region_planned_apl"
    overrides = {**presets.default_presets()["planned_apl"]["overrides"], "two_pass_tracked_print": True}
    assert switch._render_alternate(tape, where, incumbent, (presets.APL, overrides, 1.0)) == where
    carried = calls["strategy"]["defect_map"]
    assert (carried["events"], "hum" in carried["kinds"], maps.notch_spans.MAP_KEY in calls["strategy"]) == ([event], True, True)
    assert calls["timeline"] == (where, tmp_path, [(0, 8000, 0)], None)
    assert incumbent.strategy == {"hum": 50}


def test_a_candidate_without_the_planned_keys_keeps_its_strategy(tape, tmp_path, monkeypatch):
    calls = {}
    monkeypatch.setattr(
        switch.presets, "run_child", lambda source, where, engine, strategy, overlay, cache: calls.update(strategy=strategy) or where
    )
    monkeypatch.setattr(switch, "_model_stamp", lambda *_args: ())
    incumbent = SimpleNamespace(engine=presets.APL, strategy={"hum": 50})
    switch._render_alternate(tape, tmp_path / "two_pass" / "region_apl_v10", incumbent, (presets.APL, {"linear_air_gain_db": 0.0}, 1.0))
    assert calls["strategy"] == {"hum": 50}
