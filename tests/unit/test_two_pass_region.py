"""Which versions a mode compares (`modules/two_pass_region.py`) and a one-scene tape taken as one region."""

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from modules import config as cfg
from modules import two_pass, two_pass_cathar_auto, two_pass_maps, two_pass_parallel
from modules import two_pass_presets as presets
from modules import two_pass_region as region
from modules import two_pass_switch as switch
from modules.vhs_segments import Segmentation
from tests.unit import two_pass_parallel_helpers as helpers
from tests.unit.test_two_pass import RATE, _scene, _wav

APL, CATHAR, AUTO = "auto_pure_linear", "cathar", "auto"
PLANNED = ["planned_apl", "planned_cathar"]
SECONDS = 20


@pytest.fixture(name="planned", autouse=True)
def _planned(monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_PRESETS", presets.default_presets())
    monkeypatch.setattr(cfg, "TWO_PASS_REGION_CANDIDATES", list(PLANNED))
    monkeypatch.setattr(two_pass, "_engine_available", lambda _engine: True)


# ----------------------------------------------------------------------------- the mode's engine


@pytest.mark.parametrize("mode, want", [(AUTO, PLANNED), (None, PLANNED), (CATHAR, PLANNED[1:]), (APL, PLANNED[:1])])
def test_a_fixed_mode_compares_only_its_own_engine(mode, want):
    with two_pass_cathar_auto.running(mode):
        assert region.region_candidates() == want


def test_plain_engines_follow_the_same_rule(monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_REGION_CANDIDATES", [APL, CATHAR])
    with two_pass_cathar_auto.running(CATHAR):
        assert region.region_candidates() == [CATHAR]


@pytest.mark.parametrize("mode, engine, want", [(AUTO, CATHAR, PLANNED), (CATHAR, CATHAR, PLANNED[1:]), (APL, APL, PLANNED[:1])])
def test_the_renders_follow_the_mode_not_the_incumbents_engine(tmp_path, monkeypatch, mode, engine, want):
    """auto routed to cathar still renders both; cathar mode never renders the neural version."""
    monkeypatch.setattr(switch, "_alternate", lambda _o, _f, _i, what, _held=None: tmp_path / what[0])
    with two_pass_cathar_auto.running(mode):
        rendered = switch.render_alternates(tmp_path / "o.wav", tmp_path, SimpleNamespace(engine=engine), 1.0)
    assert list(rendered) == want


def _held(tmp_path, engine):
    return {**two_pass_parallel._held(None, tmp_path / "o.wav", tmp_path, 1.0, engine), "pool": None}


def test_no_neural_work_starts_beside_cathar_mode(tmp_path, monkeypatch):
    refused = mock.Mock(side_effect=AssertionError("a neural version was started"))
    monkeypatch.setattr(switch, "submit_in_context", refused)
    monkeypatch.setattr(switch, "_alternate", refused)
    monkeypatch.setattr(switch, "_apl_prep_short", lambda _held: False)
    held = _held(tmp_path, CATHAR)
    with two_pass_cathar_auto.running(CATHAR):
        switch.start_apl_prep(held)
        switch.render_apl_beside(held)
    assert not held["early"]


def test_no_cathar_version_starts_beside_auto_pure_linear_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(two_pass_parallel, "submit_cathar", mock.Mock(side_effect=AssertionError("cathar was started")))
    held = _held(tmp_path, APL)
    with two_pass_cathar_auto.running(APL):
        switch.start_cathar_alternates(held)
    assert not held["futures"]


@pytest.mark.parametrize("mode, want", [(AUTO, True), (CATHAR, False)])
def test_cathar_mode_has_nothing_to_render_beside_its_incumbent(tmp_path, monkeypatch, mode, want):
    monkeypatch.setattr(two_pass_parallel, "beside_ok", lambda *_a: True)
    with two_pass_cathar_auto.running(mode):
        assert two_pass_parallel._overlap_wanted(CATHAR, tmp_path / "o.wav", 8.0) is want


@pytest.mark.parametrize("candidates", [PLANNED[:1], [APL]])
def test_auto_pure_linear_mode_overlaps_nothing_and_asks_no_ram(tmp_path, monkeypatch, candidates):
    """No cathar render exists, and a planned APL child reads no prep: the renders follow each other, with no RAM asked."""
    monkeypatch.setattr(cfg, "TWO_PASS_REGION_CANDIDATES", candidates)
    monkeypatch.setattr(two_pass_parallel, "beside_ok", mock.Mock(side_effect=AssertionError("RAM was asked for")))
    monkeypatch.setattr(two_pass_parallel, "log_msg", mock.Mock(side_effect=AssertionError("cathar was blamed")))
    with two_pass_cathar_auto.running(APL):
        assert not two_pass_parallel._overlap_wanted(APL, tmp_path / "o.wav", 8.0)


@pytest.mark.parametrize("engine, candidates, want", [(APL, PLANNED, 107.0), (CATHAR, PLANNED, 107.0), (CATHAR, [APL], 114.0)])
def test_auto_asks_the_ram_of_both_engines_and_of_a_prep_that_is_read(monkeypatch, engine, candidates, want):
    monkeypatch.setattr(cfg, "TWO_PASS_REGION_CANDIDATES", list(candidates))
    monkeypatch.setattr(two_pass_parallel, "need_gb", lambda _s, name: 100.0 if name == CATHAR else 7.0)
    with two_pass_cathar_auto.running(AUTO):
        assert two_pass_parallel._beside_need_gb(engine, 8.0) == want


def test_the_maps_read_only_the_modes_own_versions():
    with two_pass_cathar_auto.running(CATHAR):
        assert two_pass_maps._region_overrides() == [presets.DEFAULT_PRESETS["planned_cathar"]["overrides"]]


def test_the_setting_presets_follow_the_mode(tmp_path, monkeypatch):
    from modules import two_pass_group_presets as group_presets

    monkeypatch.setattr(cfg, "TWO_PASS_CANDIDATES", ["apl_v10", "cathar_bias4"])
    monkeypatch.setattr(group_presets, "_presets_wanted", lambda *_a: True)
    monkeypatch.setattr(group_presets, "_engine_render_keys", lambda *_a: {})
    rendered = []
    monkeypatch.setattr(group_presets, "_preset_or_reuse", lambda _g, _w, name, _p, _s: rendered.append(name))
    with two_pass_cathar_auto.running(CATHAR), mock.patch.object(group_presets, "log_msg") as logged:
        group_presets.add_presets(two_pass.Group((0,), []), tmp_path / "s.wav", tmp_path, RATE)
    assert rendered == ["cathar_bias4"]
    assert "apl_v10: auto_pure_linear is not this mode's engine" in logged.call_args_list[0].args[0]


def test_the_model_switch_follows_the_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(switch, "_wanted", lambda *_a: True)
    monkeypatch.setattr(two_pass, "_engine_render_keys", lambda *_a: {})
    seen = []
    monkeypatch.setattr(switch, "_switch_one", lambda _g, _w, choice, _s: seen.append(choice[1][0]))
    incumbent = SimpleNamespace(engine=CATHAR, strategy={})
    with two_pass_cathar_auto.running(CATHAR):
        switch.add_switches(two_pass.Group((0,), []), tmp_path / "s.wav", tmp_path, RATE, incumbent)
    assert set(seen) == {CATHAR}


def test_the_left_out_versions_are_named_once():
    with two_pass_cathar_auto.running(CATHAR), mock.patch.object(region, "log_msg") as logged:
        region.log_left_out()
    assert "left out: planned_apl" in logged.call_args.args[0]
    with two_pass_cathar_auto.running(AUTO), mock.patch.object(region, "log_msg") as logged:
        region.log_left_out()
    logged.assert_not_called()


# ----------------------------------------------------------------------------- one scene, one region


def _one(seconds=SECONDS):
    return Segmentation(RATE, [_scene(0, seconds * RATE)], [])


def test_a_one_scene_tape_is_a_region_by_default():
    assert region.one_scene_is_region(_one())


@pytest.mark.parametrize(
    "name, value",
    [
        ("TWO_PASS_ONE_SCENE_REGIONS", False),
        ("TWO_PASS_REGION_SELECT", False),
        ("TWO_PASS_REGION_CANDIDATES", []),
        ("APL_MUSIC_STEM_PATH", True),
    ],
)
def test_a_one_scene_tape_keeps_the_single_pass_when_nothing_is_compared(monkeypatch, name, value):
    monkeypatch.setattr(cfg, name, value)
    assert not region.one_scene_is_region(_one())


def test_a_tape_under_the_ears_window_keeps_the_single_pass():
    from modules import two_pass_cluster

    assert region.MIN_REGION_S == two_pass_cluster.MIN_JUDGED_S
    assert not region.one_scene_is_region(_one(14))
    assert not region.one_scene_is_region(Segmentation(RATE, [], []))


def test_a_tape_whose_engine_is_missing_keeps_the_single_pass(monkeypatch):
    monkeypatch.setattr(two_pass, "_engine_available", lambda engine: engine != CATHAR)
    with two_pass_cathar_auto.running(CATHAR):
        assert not region.one_scene_is_region(_one())


@pytest.mark.parametrize("mode, want", [(CATHAR, False), (APL, False), (AUTO, True)])
def test_a_fixed_modes_own_plain_engine_is_no_version_to_compare(monkeypatch, mode, want):
    """v1.5.1's engine list in a fixed mode leaves only the single pass itself."""
    monkeypatch.setattr(cfg, "TWO_PASS_REGION_CANDIDATES", [APL, CATHAR])
    with two_pass_cathar_auto.running(mode):
        assert region.one_scene_is_region(_one()) is want


def _run_one_scene(tmp_path, monkeypatch):
    """A stub run of a one-scene tape; returns `(outcome, muxed WAV's samples, incumbent's samples)`."""
    helpers.tape(tmp_path, monkeypatch, APL)
    original = _wav(tmp_path / "o.wav", 0.1 * np.sin(np.arange(SECONDS * RATE) / 5.0) + 0.01)
    monkeypatch.setattr(two_pass, "_segmentation", lambda *_a: _one())
    monkeypatch.setattr(cfg, "TWO_PASS_REGION_CANDIDATES", [APL, CATHAR])
    monkeypatch.setattr(cfg, "TWO_PASS_GATE_DEFECTS", False)
    muxed = []
    monkeypatch.setattr(two_pass, "_mux", lambda _w, _o, restored, _s, _out: muxed.append(helpers.samples(restored)))
    outcome = two_pass.run(AUTO, tmp_path, original, tmp_path / "v.mkv", tmp_path / "out.mkv", float(SECONDS))
    held = [helpers.samples(path) for path in (tmp_path / "two_pass" / "incumbent").glob("*.wav") if path.name != "whole_blend.wav"]
    return outcome, muxed, held


@pytest.mark.parametrize("parallel", [True, False])
def test_a_kept_region_muxes_the_single_pass_itself(tmp_path, monkeypatch, parallel):
    monkeypatch.setattr(cfg, "TWO_PASS_PARALLEL", parallel)
    with mock.patch.object(helpers, "verdict", _level):
        outcome, muxed, held = _run_one_scene(tmp_path, monkeypatch)
    assert outcome is True
    assert (tmp_path / "two_pass" / "region_cathar").is_dir()
    np.testing.assert_array_equal(muxed[0], held[0])


def _level(_source, _render, _tape=None):
    from modules.ear import judge

    return judge.Verdict({"hiss_prog_excess_db.output.median": 2.0}, [], 2.0, 0.1)


def _cathar_wins(_source, render, _tape=None):
    from modules.ear import judge

    value = 0.0 if "region_cathar" in str(render) or "whole_blend" in str(render) else 2.0
    return judge.Verdict({"hiss_prog_excess_db.output.median": value}, [], value, 0.1)


def test_a_better_version_takes_the_whole_tape(tmp_path, monkeypatch):
    with mock.patch.object(helpers, "verdict", _cathar_wins):
        outcome, muxed, held = _run_one_scene(tmp_path, monkeypatch)
    assert outcome is True
    assert len(muxed[0]) == len(held[0])
    assert not np.array_equal(muxed[0], held[0])


def test_a_failed_gate_ships_the_single_pass(tmp_path, monkeypatch):
    with mock.patch.object(helpers, "verdict", mock.Mock(side_effect=ValueError("gate"))):
        outcome, muxed, held = _run_one_scene(tmp_path, monkeypatch)
    assert outcome is True
    np.testing.assert_array_equal(muxed[0], held[0])


def test_the_key_off_leaves_the_tape_to_the_single_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_ONE_SCENE_REGIONS", False)
    outcome, muxed, _held_audio = _run_one_scene(tmp_path, monkeypatch)
    assert outcome is False
    assert not muxed
    assert not (tmp_path / "two_pass").exists()


def test_a_tape_two_pass_has_no_engine_for_takes_the_one_scene_path(tmp_path, monkeypatch):
    helpers.tape(tmp_path, monkeypatch, "auto_ffmpeg_native")
    monkeypatch.setattr(two_pass, "_segmentation", lambda *_a: _one())
    with mock.patch.object(two_pass, "one_scene", return_value=False) as single, mock.patch.object(region, "log_msg") as logged:
        assert two_pass.run(AUTO, tmp_path, tmp_path / "o.wav", tmp_path / "v.mkv", tmp_path / "out.mkv", 20.0) is False
    single.assert_called_once()
    assert "the single pass runs on the whole tape" in logged.call_args.args[0]
    assert not (tmp_path / "two_pass" / "incumbent").exists()
