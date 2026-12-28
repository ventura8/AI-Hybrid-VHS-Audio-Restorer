"""cathar's repair ahead of APL engaged in auto alone (`auto_cathar_repair_for_apl`, off) or by the explicit switch."""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import modules.config as cfg
import modules.processing as processing
from modules import event_repair, stage_cache_key, two_pass, two_pass_cathar_auto, two_pass_maps
from modules.vhs_segments import Scene

pytestmark = pytest.mark.usefixtures("group_engines")

RATE = 8000
APL, CATHAR, AUTO = two_pass.APL, two_pass.CATHAR, two_pass.AUTO
MAP = {"version": 2, "sample_rate": RATE, "source_sha": "0" * 64, "events": [{"type": "click", "start": 10, "end": 20}]}
EMPTY = {**MAP, "events": []}


@pytest.fixture(autouse=True)
def _reset_mode():
    yield
    two_pass_cathar_auto.begin(None)


@pytest.fixture(name="auto_key")
def _auto_key(monkeypatch):
    monkeypatch.setattr(cfg, "AUTO_CATHAR_REPAIR_FOR_APL", True)
    return monkeypatch


def test_both_keys_ship_off_and_enter_the_neural_key():
    assert cfg.CONFIG["auto_cathar_repair_for_apl"] is False
    assert cfg.AUTO_CATHAR_REPAIR_FOR_APL is False
    identity = stage_cache_key.config_identity()
    assert "auto_cathar_repair_for_apl" in identity
    assert "two_pass_cathar_repair_for_apl" in identity


def test_auto_engages_an_apl_group_with_spans(auto_key):
    assert two_pass_cathar_auto.engaged(AUTO, APL, MAP)


def test_auto_never_engages_a_cathar_group(auto_key):
    assert not two_pass_cathar_auto.engaged(AUTO, CATHAR, MAP)


@pytest.mark.parametrize("defect_map", [None, EMPTY, {"version": 9}])
def test_no_map_or_no_span_never_engages(auto_key, defect_map):
    assert not two_pass_cathar_auto.engaged(AUTO, APL, defect_map)


def test_explicit_apl_with_the_auto_key_is_not_engaged(auto_key):
    assert not two_pass_cathar_auto.engaged(APL, APL, MAP)
    assert not two_pass_cathar_auto.wanted(APL)


def test_the_switch_engages_apl_in_any_mode(monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_CATHAR_REPAIR_FOR_APL", True)
    assert all(two_pass_cathar_auto.engaged(mode, APL, MAP) for mode in (AUTO, APL, CATHAR))


def test_both_off_engage_nothing():
    assert not two_pass_cathar_auto.engaged(AUTO, APL, MAP)


def test_a_render_keeps_the_map_only_when_engaged(auto_key):
    two_pass_cathar_auto.begin(AUTO)
    strategy = {"mode": "x", "cathar_repair_map": MAP}
    assert two_pass_cathar_auto.for_render(APL, strategy) is strategy
    assert two_pass_cathar_auto.for_render(CATHAR, strategy) == {"mode": "x"}
    plain = {"mode": "x"}
    assert two_pass_cathar_auto.for_render(APL, plain) is plain
    assert two_pass_cathar_auto.for_render(APL, None) is None


def test_an_empty_map_renders_the_plain_strategy(auto_key):
    two_pass_cathar_auto.begin(AUTO)
    assert two_pass_cathar_auto.for_render(APL, {"mode": "x", "cathar_repair_map": EMPTY}) == {"mode": "x"}


def _render_strategy(monkeypatch, tmp_path, engine, strategy):
    """The strategy `_render_now` hands the pre-conditioning (a mock chain stops there)."""
    seen = {}

    class Stop(Exception):
        pass

    def resolve(_dir, _source, _duration, _engine, handed):
        seen["strategy"] = handed
        raise Stop

    monkeypatch.setattr(processing, "_resolve_preconditioned_audio", resolve)
    with pytest.raises(Stop):
        two_pass._render_now(Path("s.wav"), tmp_path, engine, strategy, duration=1.0)
    return seen["strategy"]


def test_render_now_strips_the_map_from_an_unengaged_render(monkeypatch, tmp_path):
    two_pass_cathar_auto.begin(APL)
    monkeypatch.setattr(cfg, "AUTO_CATHAR_REPAIR_FOR_APL", True)
    assert _render_strategy(monkeypatch, tmp_path, APL, {"cathar_repair_map": MAP}) == {}


def test_render_now_hands_an_engaged_strategy_as_it_is(auto_key, tmp_path):
    two_pass_cathar_auto.begin(AUTO)
    strategy = {"cathar_repair_map": MAP}
    assert _render_strategy(auto_key, tmp_path, APL, strategy) is strategy


def test_the_incumbent_never_carries_the_map(auto_key, tmp_path):
    two_pass_cathar_auto.begin(AUTO)
    original = tmp_path / "o.wav"
    sf.write(str(original), np.zeros((RATE, 1), dtype=np.float32), RATE, subtype="FLOAT")
    seen = []
    auto_key.setattr(two_pass, "render", lambda _o, _f, engine, strategy, _d: seen.append(strategy) or tmp_path / "r.wav")
    incumbent = two_pass.render_incumbent(original, tmp_path / "two_pass", CATHAR, {"cathar_repair_map": MAP}, 1.0)
    assert seen == [{}]
    assert incumbent.strategy == {}


def _scene(start, stop):
    return Scene(start, stop, "recording", 0, "speech", {}, {"crackle": False, "clipped": False, "dropouts": 0})


def _group_map(tmp_path):
    (tmp_path / event_repair.DEFECT_MAP_NAME).write_text(json.dumps(MAP), encoding="utf-8")
    original = tmp_path / "o.wav"
    sf.write(str(original), np.zeros((RATE, 1), dtype=np.float32), RATE, subtype="FLOAT")
    group = two_pass.Group(("k",), [_scene(0, RATE)])
    two_pass_maps.set_group_maps(tmp_path / "two_pass", original, group, (RATE, 0))
    return group.cathar_repair_map


def test_auto_builds_the_group_map_with_the_auto_key(auto_key, tmp_path):
    two_pass_cathar_auto.begin(AUTO)
    assert _group_map(tmp_path)["events"][0]["type"] == "click"


def test_explicit_apl_builds_no_map_with_the_auto_key(auto_key, tmp_path):
    two_pass_cathar_auto.begin(APL)
    assert _group_map(tmp_path) is None


def test_pass_one_writes_the_map_for_auto_with_the_auto_key(auto_key, tmp_path):
    written = []
    auto_key.setattr(two_pass_maps.defect_map, "defect_map_for", lambda *args: written.append(args) or {})
    two_pass_cathar_auto.begin(APL)
    assert two_pass_maps.write_defect_map("o.wav", tmp_path, None) is None
    two_pass_cathar_auto.begin(AUTO)
    assert two_pass_maps.write_defect_map("o.wav", tmp_path, None) == {}
    assert len(written) == 1


def test_run_names_the_mode_during_the_run_and_forgets_it_after(monkeypatch, tmp_path):
    seen = []

    def segmentation(_o, _w):
        seen.append(two_pass_cathar_auto.current_mode())
        return type("S", (), {"scenes": [1]})()

    monkeypatch.setattr(two_pass, "_segmentation", segmentation)
    assert two_pass.run(AUTO, tmp_path, "o.wav", "v.mp4", "out.mp4", 1.0) is False
    assert seen == [AUTO]
    assert two_pass_cathar_auto.current_mode() is None


def test_run_forgets_the_mode_when_it_fails(monkeypatch, tmp_path):
    def segmentation(_o, _w):
        raise RuntimeError("boom")

    monkeypatch.setattr(two_pass, "_segmentation", segmentation)
    with pytest.raises(RuntimeError):
        two_pass.run(AUTO, tmp_path, "o.wav", "v.mp4", "out.mp4", 1.0)
    assert two_pass_cathar_auto.current_mode() is None


def test_has_spans_reads_the_map_a_folder_keeps(tmp_path):
    path = tmp_path / event_repair.DEFECT_MAP_NAME
    path.write_text(json.dumps(MAP), encoding="utf-8")
    assert event_repair.has_spans(event_repair.read_map(tmp_path))
    assert not event_repair.has_spans(EMPTY)
    assert not event_repair.has_spans(path)


def _child_render(tmp_path, monkeypatch, mode, overrides):
    """`two_pass_switch._render_alternate` with the child mocked: it reads the overlay as the child's configuration and
    renders through `for_render` without the run's mode (a child interpreter never sees it); its strategy comes back."""
    import yaml

    from modules import two_pass_presets, two_pass_switch

    seen = {}

    def child(_source, _where, engine, strategy, overlay, _cache, _duration=None):
        data = yaml.safe_load(Path(overlay).read_text(encoding="utf-8"))
        two_pass_cathar_auto.begin(None)
        monkeypatch.setattr(cfg, "TWO_PASS_CATHAR_REPAIR_FOR_APL", bool(data.get("two_pass_cathar_repair_for_apl")))
        monkeypatch.setattr(cfg, "AUTO_CATHAR_REPAIR_FOR_APL", bool(data.get("auto_cathar_repair_for_apl")))
        seen["strategy"] = two_pass_cathar_auto.for_render(engine, strategy)
        return Path("out.wav")

    monkeypatch.setattr(two_pass_presets, "run_child", child)
    original = tmp_path / "tape.wav"
    sf.write(str(original), np.zeros((RATE, 2), np.float32), RATE)
    incumbent = two_pass.Incumbent(Path("i.wav"), {"cathar_repair_map": MAP}, APL)
    with two_pass_cathar_auto.running(mode):
        two_pass_switch._render_alternate(original, tmp_path / "alt", incumbent, (APL, overrides, 1.0))
    return seen["strategy"]


def test_a_child_render_keeps_the_auto_decision(auto_key, tmp_path):
    assert "cathar_repair_map" in _child_render(tmp_path, auto_key, AUTO, {"apl_expander_depth_db": 9})


def test_a_child_render_outside_auto_drops_the_map(auto_key, tmp_path):
    assert "cathar_repair_map" not in _child_render(tmp_path, auto_key, APL, {"apl_expander_depth_db": 9})


def test_carried_sets_the_explicit_key_only_when_engaged(auto_key):
    assert two_pass_cathar_auto.carried({"a": 1}, AUTO) == {"a": 1, "two_pass_cathar_repair_for_apl": True}
    plain = {"a": 1}
    assert two_pass_cathar_auto.carried(plain, APL) is plain
    named = {"two_pass_cathar_repair_for_apl": False}
    assert two_pass_cathar_auto.carried(named, AUTO) is named


def test_carried_keeps_the_overrides_with_both_keys_off(monkeypatch):
    plain = {}
    two_pass_cathar_auto.begin(AUTO)
    assert two_pass_cathar_auto.carried(plain) is plain
