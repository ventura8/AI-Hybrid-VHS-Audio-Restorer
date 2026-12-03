"""Where `two_pass_cathar_repair_for_apl` reaches the pipeline: two-pass's group maps, the neural key, APL's chain."""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import modules.config as cfg
import modules.processing as processing
from modules import cathar_repair_apl, event_repair, physical_repair, stage_cache_key, two_pass, two_pass_maps
from modules.vhs_segments import Scene

RATE = 8000
FLAGS = dict.fromkeys(processing.NEURAL_FLAGS, False)


def _event(kind, start, end, channel=None):
    return {"type": kind, "start": start, "end": end, "channel": channel, "severity": 0.5, "meta": {}}


def _wav(path, audio):
    sf.write(str(path), audio, RATE, subtype="FLOAT")
    return path


def _map(*events):
    return {"version": 2, "sample_rate": RATE, "source_sha": "0" * 64, "events": list(events)}


def test_the_switch_ships_off():
    assert cfg.CONFIG["two_pass_cathar_repair_for_apl"] is False
    assert cfg.TWO_PASS_CATHAR_REPAIR_FOR_APL is False


def test_the_switch_enters_the_neural_key():
    assert "two_pass_cathar_repair_for_apl" not in stage_cache_key.POST_NEURAL_CONFIG_KEYS
    assert "two_pass_cathar_repair_for_apl" in stage_cache_key.config_identity()


def test_the_map_moves_the_neural_key():
    plain = stage_cache_key.neural_call(1.0, None, {"mode": "x"}, FLAGS, RATE)
    mapped = stage_cache_key.neural_call(1.0, None, {"mode": "x", "cathar_repair_map": _map(_event("click", 1, 2))}, FLAGS, RATE)
    assert stage_cache_key.key_of(plain) != stage_cache_key.key_of(mapped)


def _patched_repair(monkeypatch, plan):
    calls = []
    monkeypatch.setattr(physical_repair, "APL_ENABLE_PHYSICAL_REPAIR", True)
    monkeypatch.setattr(physical_repair, "_cli_available", lambda: True)
    monkeypatch.setattr(physical_repair, "_stage_plan", lambda _s, _st: dict(plan))
    monkeypatch.setattr(physical_repair, "_apply_plan", lambda wav, _d, plan, _t: calls.append(("plan", dict(plan))) or Path("a.wav"))
    monkeypatch.setattr(physical_repair, "repair_events", lambda wav, *_a: calls.append(("events", wav)) or wav)
    monkeypatch.setattr(cathar_repair_apl, "protect", lambda wav, ref, _s, _d: calls.append(("protect", wav, ref)) or Path("k.wav"))
    monkeypatch.setattr(physical_repair, "_run_stages", lambda wav, _d, plan, _t: calls.append(("azimuth", wav, plan)) or Path("z.wav"))
    return calls


REPAIRED = {"cathar_repaired_map": _map(_event("click", 1, 5))}


def test_physical_repair_keeps_cathars_spans_and_runs_azimuth_last(tmp_path, monkeypatch):
    calls = _patched_repair(monkeypatch, {"decrackle": True, "azimuth": True})
    assert physical_repair.apply_when_needed("s.wav", tmp_path, REPAIRED) == Path("z.wav")
    expected = [("plan", {"decrackle": True, "azimuth": False}), ("events", Path("a.wav")), ("protect", Path("a.wav"), "s.wav")]
    assert calls == expected + [("azimuth", Path("k.wav"), {"azimuth": True})]


def test_physical_repair_without_a_stage_still_protects(tmp_path, monkeypatch):
    calls = _patched_repair(monkeypatch, {"decrackle": False, "azimuth": False})
    assert physical_repair.apply_when_needed("s.wav", tmp_path, REPAIRED) == Path("k.wav")
    assert calls == [("events", "s.wav"), ("protect", "s.wav", "s.wav")]


def test_neural_output_hands_the_repaired_input_and_strategy_on(monkeypatch, tmp_path):
    seen = {}

    class Stop(Exception):
        pass

    def defect_repairs(wav, _dir, strategy):
        seen.update(wav=wav, strategy=strategy)
        raise Stop

    monkeypatch.setattr(processing._cathar_repair_apl, "apply_when_needed", lambda wav, _d, s, _t: ("cathar.wav", {**s, "handed": True}))
    monkeypatch.setattr(processing._apl_chain, "defect_repairs", defect_repairs)
    with pytest.raises(Stop):
        processing._neural_output("in.wav", tmp_path, 1.0, None, {"mode": "auto_pure_linear"}, FLAGS)
    assert seen == {"wav": "cathar.wav", "strategy": {"mode": "auto_pure_linear", "handed": True}}


def _scene(start, stop):
    return Scene(start, stop, "recording", 0, "speech", {}, {"crackle": False, "clipped": False, "dropouts": 0})


def _group(tmp_path):
    events = [_event("click", RATE, RATE + 8), _event("hum", 2 * RATE, 3 * RATE), _event("buzz", RATE, 2 * RATE)]
    (tmp_path / event_repair.DEFECT_MAP_NAME).write_text(json.dumps(_map(*events)), encoding="utf-8")
    original = _wav(tmp_path / "o.wav", np.zeros((4 * RATE, 1), dtype=np.float32))
    group = two_pass.Group(("k",), [_scene(0, 4 * RATE)])
    two_pass_maps.set_group_maps(tmp_path / "two_pass", original, group, (RATE, 0))
    return group


def test_off_a_group_carries_no_map(tmp_path):
    group = _group(tmp_path)
    assert group.defect_map is None and group.cathar_repair_map is None
    assert two_pass_maps.stamp_maps(group) == [] and two_pass_maps.with_maps(group, {}) == {}


def test_on_a_group_carries_the_cathar_map_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_CATHAR_REPAIR_FOR_APL", True)
    group = _group(tmp_path)
    assert group.defect_map is None
    assert [e["type"] for e in group.cathar_repair_map["events"]] == ["click", "hum"]
    assert two_pass_maps.stamp_maps(group) == [["cathar_repair_map", group.cathar_repair_map]]


def test_the_group_strategy_takes_the_cathar_map(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_CATHAR_REPAIR_FOR_APL", True)
    group = _group(tmp_path)
    monkeypatch.setattr(two_pass, "_scan", lambda _s, engine: {"mode": engine})
    assert two_pass._scanned(group, "s.wav", "auto_pure_linear")["cathar_repair_map"] == group.cathar_repair_map


def test_the_switch_alone_has_pass_one_write_the_map(tmp_path, monkeypatch):
    written = []
    monkeypatch.setattr(two_pass_maps.defect_map, "defect_map_for", lambda *args: written.append(args) or {})
    assert two_pass_maps.write_defect_map("o.wav", tmp_path, None) is None
    monkeypatch.setattr(cfg, "TWO_PASS_CATHAR_REPAIR_FOR_APL", True)
    assert two_pass_maps.write_defect_map("o.wav", tmp_path, None) == {}
    assert len(written) == 1
