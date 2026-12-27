"""Whole-tape region alternates, blend collisions, and child overlay/timeline guards."""

import json
import subprocess
import traceback
from pathlib import Path

import numpy as np
import pytest

import modules.two_pass_presets as presets
import modules.two_pass_switch as switch
from modules import analysis_timeline, batch_parent, memory_guard, preset_render, two_pass, utils
from tests.unit.test_two_pass import RATE, _wav
from tests.unit.test_two_pass_switch import APL, CATHAR, DISTANCE, SCALE, _run, make_tape
from tests.unit.two_pass_fakes import load_child_config

_tape = pytest.fixture(name="tape")(make_tape)


def test_region_folders_and_cuts_distinguish_case_on_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(two_pass, "_engine_available", lambda _engine: True)
    monkeypatch.setattr(switch.cfg, "TWO_PASS_REGION_SELECT", True)
    monkeypatch.setattr(switch.cfg, "TWO_PASS_REGION_CANDIDATES", ["Mix", "MIX"])
    monkeypatch.setattr(switch, "_render_alternate", lambda _source, where, *_args: where.name.casefold())
    monkeypatch.setattr(two_pass, "cut_incumbent", lambda _wav, _group, path, _rate: path.name.casefold())
    for name, strength in [("Mix", 1.5), ("MIX", 1.25)]:
        monkeypatch.setitem(switch.cfg.TWO_PASS_PRESETS, name, {"engine": CATHAR, "overrides": {"cathar_alpha": strength}})
    incumbent = two_pass.Incumbent(tmp_path / "held.wav", {}, engine=CATHAR)
    incumbent.alternates = switch.render_alternates(incumbent.path, tmp_path, incumbent, 1.0)
    group = two_pass.Group((0,), [])
    switch.add_regions(group, tmp_path, RATE, incumbent)
    assert len(set(incumbent.alternates.values())) == 2
    assert len(set(group.renders.values())) == 2


def _child_runner(monkeypatch, load=load_child_config):
    """Run the child entry point with a stub stage. Only its exit status and output reach the parent."""
    monkeypatch.setattr(batch_parent, "start_watchdog", lambda _stop: None)

    def run(cmd, env, **_kwargs):
        output = ""
        try:
            with monkeypatch.context() as child:
                load(child, Path(env["AI_RESTORE_CONFIG"]))
                status = preset_render.main(cmd[3:])
        except Exception:
            status, output = 1, traceback.format_exc()
        if status:
            raise subprocess.CalledProcessError(status, cmd, output=output)

    monkeypatch.setattr(utils, "run_command_with_progress", run)


@pytest.mark.parametrize("failure_mode", ["missing", "reappeared", "invalid", "lost_after_load"])
def test_lost_overlay_fails_the_parent_even_with_launch_settings(tmp_path, monkeypatch, failure_mode):
    folder = tmp_path / ".temp_work_clip" / "two_pass" / "preset_test"
    folder.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    presets.write_overlay(tmp_path, {}, {"cathar_alpha": 1.0})
    overlay = presets.write_overlay(folder, {}, {"cathar_alpha": 1.5})
    calls = []

    def lose_overlay(child, path):
        held = path.with_suffix(".held")
        if failure_mode == "lost_after_load":
            load_child_config(child, path)
            path.rename(held)
            return
        path.rename(held)
        if failure_mode == "invalid":
            path.write_text("invalid: [", encoding="utf-8")
        load_child_config(child, path)
        if failure_mode == "reappeared":
            held.rename(path)

    def stage(_source, where, *_args):
        calls.append(where)
        wav = where / "wrong.wav"
        wav.write_bytes(b"fallback")
        return wav

    _child_runner(monkeypatch, lose_overlay)
    monkeypatch.setattr(two_pass, "render", stage)
    with pytest.raises(memory_guard.VanishedWorkFile) as failure:
        presets.run_child(folder.parent / "source.wav", folder, CATHAR, {}, overlay)
    assert failure.value.__cause__.returncode == presets.EXIT_MISSING_WORK_FILE
    assert calls == []
    assert not (folder / presets.RESULT_NAME).exists()


def _region_child(monkeypatch, work, stage):
    source = _wav(work / "source.wav", np.zeros(RATE))
    monkeypatch.setattr(switch.cfg, "TWO_PASS_TRACKED_PRINT", False)
    monkeypatch.setattr(switch.cfg, "TWO_PASS_CONTROL_CURVES", False)
    monkeypatch.setattr(switch.cfg, "TWO_PASS_REGION_SELECT", True)
    monkeypatch.setattr(switch.cfg, "TWO_PASS_REGION_CANDIDATES", ["tracked"])
    monkeypatch.setitem(switch.cfg.TWO_PASS_PRESETS, "tracked", {"engine": CATHAR, "overrides": {"two_pass_tracked_print": True}})
    monkeypatch.setattr(two_pass, "_engine_available", lambda _engine: True)
    monkeypatch.setattr(two_pass, "render", stage)
    _child_runner(monkeypatch)
    with memory_guard.guarding(work):
        return switch.render_alternates(source, work / "two_pass", two_pass.Incumbent(source, {}, engine=CATHAR), 1.0)


@pytest.mark.parametrize("missing", [analysis_timeline.ANALYSIS_NAME, analysis_timeline.SEGMENTS_NAME])
def test_missing_region_analysis_fails_the_parent_file(tmp_path, monkeypatch, missing):
    work = tmp_path / ".temp_work_clip"
    work.mkdir()
    if missing == analysis_timeline.SEGMENTS_NAME:
        np.savez(work / analysis_timeline.ANALYSIS_NAME, meta=[RATE, 100, 1], centres=[4000])
    else:
        (work / analysis_timeline.SEGMENTS_NAME).write_text('{"scenes": []}', encoding="utf-8")
    with pytest.raises(memory_guard.VanishedWorkFile) as failure:
        _region_child(monkeypatch, work, lambda *_args: pytest.fail("stage ran"))
    assert failure.value.__cause__.returncode == presets.EXIT_MISSING_WORK_FILE


def test_missing_external_resource_only_drops_the_region_preset(tmp_path, monkeypatch):
    def stage(*_args):
        raise FileNotFoundError(2, "missing model", str(tmp_path / "external.onnx"))

    work = tmp_path / ".temp_work_clip"
    work.mkdir()
    np.savez(work / analysis_timeline.ANALYSIS_NAME, meta=[RATE, 100, 1], centres=[4000])
    (work / analysis_timeline.SEGMENTS_NAME).write_text('{"scenes": []}', encoding="utf-8")
    assert _region_child(monkeypatch, work, stage) == {}


@pytest.mark.parametrize("name", ["switch_custom", "region_custom", "switch_apl_uvr", "region_cathar"])
def test_a_preset_name_cannot_activate_a_disabled_blend(tmp_path, monkeypatch, tape, name):
    _ordinary_preset(monkeypatch, name)
    settings = {"TWO_PASS_MODEL_SWITCH": False, "TWO_PASS_REGION_SELECT": False}
    groups, output = _run(tmp_path, monkeypatch, tape, settings)
    assert [group.engine for group in groups] == [name] * 2
    assert output.name == "stitched.wav"


@pytest.mark.parametrize("setting", ["two_pass_tracked_print", "two_pass_control_curves"])
def test_region_preset_can_request_its_own_timeline(tmp_path, monkeypatch, setting):
    source = _wav(tmp_path / "source.wav", np.zeros(RATE))
    where = tmp_path / "two_pass" / "region_test"
    monkeypatch.setattr(switch.cfg, "TWO_PASS_TRACKED_PRINT", False)
    monkeypatch.setattr(switch.cfg, "TWO_PASS_CONTROL_CURVES", False)
    monkeypatch.setattr(presets, "run_child", lambda *_a: analysis_timeline.find(where))
    incumbent = two_pass.Incumbent(source, {}, engine=CATHAR)
    path = switch._render_alternate(source, where, incumbent, (CATHAR, {setting: "true"}, 1.0))
    assert path == where / analysis_timeline.FILE_NAME


@pytest.mark.parametrize("setting", ["TWO_PASS_TRACKED_PRINT", "TWO_PASS_CONTROL_CURVES"])
@pytest.mark.parametrize("overrides", [{}, {"cathar_suppress_noise_bias": 4.0}])
def test_whole_tape_alternates_get_the_analysis_timeline(tmp_path, monkeypatch, overrides, setting):
    source = _wav(tmp_path / "source.wav", np.zeros(RATE))
    where = tmp_path / "two_pass" / "region_test"
    monkeypatch.setattr(switch.cfg, setting, True)
    monkeypatch.setattr(two_pass, "render", lambda *_a: analysis_timeline.find(where))
    monkeypatch.setattr(presets, "run_child", lambda *_a: analysis_timeline.find(where))
    incumbent = two_pass.Incumbent(source, {}, engine=CATHAR)
    path = switch._render_alternate(source, where, incumbent, (CATHAR, overrides, 1.0))
    assert path == where / analysis_timeline.FILE_NAME
    assert json.loads(path.read_text(encoding="utf-8"))["pieces"] == [[0, RATE, 0]]


def test_region_child_gets_the_video_duration(tmp_path, monkeypatch):
    source = _wav(tmp_path / "source.wav", np.zeros(89 * RATE))
    where = tmp_path / "two_pass" / "region_test"
    seen = []

    def child(cmd, **_kwargs):
        seen.append(cmd[-1])
        wav = where / "out.wav"
        wav.write_bytes(b"fake")
        (where / presets.RESULT_NAME).write_text(str(wav), encoding="utf-8")

    monkeypatch.setattr(utils, "run_command_with_progress", child)
    incumbent = two_pass.Incumbent(source, {}, engine=CATHAR)
    switch._render_alternate(source, where, incumbent, (CATHAR, {"cathar_suppress_noise_bias": 4.0}, 91.0))
    assert seen == ["91.0"]


def _ordinary_preset(monkeypatch, name):
    monkeypatch.setitem(SCALE, name, 0.8)
    monkeypatch.setitem(DISTANCE, name, 0.01)
    monkeypatch.setattr(switch.cfg, "TWO_PASS_CANDIDATES", [name])
    monkeypatch.setitem(switch.cfg.TWO_PASS_PRESETS, name, {"engine": APL, "overrides": {"pause_floor_fill_db": 24.0}})


def test_preset_named_for_skipped_incumbent_region_uses_waveform_stitch(tmp_path, monkeypatch, tape):
    _ordinary_preset(monkeypatch, "region_cathar")
    monkeypatch.setattr(two_pass, "_scan", lambda *_a: {"mode": CATHAR, "sync_method": "shift"})
    settings = {"TWO_PASS_REGION_SELECT": True, "TWO_PASS_REGION_CANDIDATES": [CATHAR]}
    groups, output = _run(tmp_path, monkeypatch, tape, settings)
    assert [group.engine for group in groups] == ["region_cathar"] * 2
    assert not (tmp_path / "two_pass" / "region_cathar").exists()
    assert output.name == "stitched.wav"


def test_preset_named_for_skipped_incumbent_model_uses_waveform_stitch(tmp_path, monkeypatch, tape):
    _ordinary_preset(monkeypatch, "switch_apl_roformer")
    groups, output = _run(tmp_path, monkeypatch, tape, {"TWO_PASS_MODEL_SWITCH": True, "TWO_PASS_REGION_CANDIDATES": []})
    assert [group.engine for group in groups] == ["switch_apl_roformer"] * 2
    assert output.name == "stitched.wav"


@pytest.mark.usefixtures("renders_by_name")
@pytest.mark.parametrize(("name", "setting"), [("region_cathar", "TWO_PASS_REGION_SELECT"), ("switch_apl_uvr", "TWO_PASS_MODEL_SWITCH")])
def test_preset_and_blended_candidate_can_both_compete(tmp_path, monkeypatch, tape, name, setting):
    _ordinary_preset(monkeypatch, name)
    monkeypatch.setitem(SCALE, f"{name}.blend", 0.6)
    monkeypatch.setitem(DISTANCE, f"{name}.blend", 0.05)
    monkeypatch.setitem(DISTANCE, name, 1.0)
    groups, output = _run(tmp_path, monkeypatch, tape, {setting: True, "TWO_PASS_REGION_CANDIDATES": [CATHAR]})
    assert [group.engine for group in groups] == [f"{name}.blend"] * 2
    assert all(group.renders[name].is_file() for group in groups)
    assert output.name == "whole_blend.wav"


def test_a_failed_switch_leaves_only_the_ordinary_preset(tmp_path, monkeypatch, tape):
    _ordinary_preset(monkeypatch, "switch_apl_uvr")
    child = presets.run_child

    def fail_switch(source, folder, *args):
        if folder.name == "preset_switch_apl_uvr.blend":
            raise RuntimeError("model unavailable")
        return child(source, folder, *args)

    monkeypatch.setattr(presets, "run_child", fail_switch)
    groups, output = _run(tmp_path, monkeypatch, tape, {"TWO_PASS_MODEL_SWITCH": True, "TWO_PASS_REGION_CANDIDATES": []})
    assert [group.engine for group in groups] == ["switch_apl_uvr"] * 2
    assert not any(map(switch.is_blended, groups))
    assert all("switch_apl_uvr.blend" not in group.renders for group in groups)
    assert output.name == "stitched.wav"
