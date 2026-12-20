"""Resolve analysis files within the job and fail when they go missing."""

import numpy as np
import pytest

from modules import analysis_timeline as timeline
from modules import memory_guard, two_pass, two_pass_presets, two_pass_reuse, two_pass_switch, utils, wow_warp
from tests.unit.test_two_pass import RATE, _wav
from tests.unit.test_two_pass_alternates import _child_runner
from tests.unit.test_two_pass_presets import _group_preset
from tests.unit.two_pass_fakes import load_child_config


@pytest.mark.parametrize("stale", [False, True])
def test_sub_hop_recording_has_no_timeline_rows(tmp_path, monkeypatch, stale):
    work = tmp_path / ".temp_work_short"
    work.mkdir()
    source = _wav(work / "short.wav", np.zeros(RATE // 2))
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_HOP_MS", 1000)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_CONTROL_CURVES", True)
    if stale:
        np.savez(work / timeline.ANALYSIS_NAME, meta=[RATE, 100, 1], centres=[400], row_floor_db=[[-50]], row_level_db=[-30])
        timeline.write(work, work, [(0, RATE, 0)])
    segmentation = two_pass._segmentation(source, work)
    assert not two_pass.one_scene("auto", work, source, segmentation, ())
    assert timeline.for_folder(work / "stage") is None
    with np.load(work / timeline.ANALYSIS_NAME, allow_pickle=False) as archive:
        assert "row_level_db" not in archive


@pytest.mark.parametrize("folder_name", [".temp_work_tape", "work"])
def test_single_scene_under_two_pass_reads_its_own_analysis(tmp_path, folder_name):
    work = tmp_path / "two_pass" / folder_name
    path = timeline.write(work, work, [(0, 100, 0)])
    for folder, rate in [(tmp_path, 2000), (work, 1000)]:
        np.savez(folder / timeline.ANALYSIS_NAME, meta=[rate, 100, 1], centres=[400], row_floor_db=[[-50]], row_level_db=[-30])
        (folder / timeline.SEGMENTS_NAME).write_text('{"scenes": []}', encoding="utf-8")
    assert timeline.load(path).rate == 1000


@pytest.mark.parametrize("parent", ["captures", "two_pass"])
@pytest.mark.parametrize("single", [True, False])
@pytest.mark.parametrize("missing", [timeline.ANALYSIS_NAME, timeline.SEGMENTS_NAME])
def test_a_missing_work_file_is_fatal(tmp_path, single, missing, parent):
    work = tmp_path / parent / ".temp_work_tape"
    folder = work if single else work / "two_pass" / "group_00"
    path = timeline.write(folder, work, [(0, 100, 0)])
    if missing == timeline.SEGMENTS_NAME:
        np.savez(work / timeline.ANALYSIS_NAME, meta=[1000, 100, 1], centres=[400], row_floor_db=[[-50]], row_level_db=[-30])
    else:
        (work / timeline.SEGMENTS_NAME).write_text('{"scenes": []}', encoding="utf-8")
    with pytest.raises(FileNotFoundError) as error:
        timeline.load(path)
    assert error.value.filename == str(work / missing)


def _prepare_child(tmp_path, monkeypatch, region, warped):
    work = tmp_path / ".temp_work_clip"
    root = work / "two_pass"
    folder = root / ("region_test" if region else "group_00")
    folder.mkdir(parents=True)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_TRACKED_PRINT", False)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_CONTROL_CURVES", False)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_WOW_CORRECT", warped)
    np.savez(work / timeline.ANALYSIS_NAME, meta=[RATE, 100, 1], centres=[400], row_floor_db=[[-50]], row_level_db=[-30])
    (work / timeline.SEGMENTS_NAME).write_text('{"scenes": []}', encoding="utf-8")
    if warped:
        wow_warp.save_warp(root / wow_warp.WARP_NAME, [(0, RATE, [0, RATE], [0, RATE])], RATE)
    return folder


def _run_child(folder, region, overrides):
    source = _wav(folder.parent / "source.wav" if region else folder / "source.wav", np.zeros(RATE))
    if not region:
        return _group_preset(folder, "local", overrides)
    incumbent = two_pass.Incumbent(source, {}, engine="cathar")
    return two_pass_switch._render_alternate(source, folder, incumbent, ("cathar", overrides, 1.0))


def _read_stage(_processing, paths, *_args):
    """Keep the real marker and receipt writers, replacing only the audio chain."""
    engine_dir = paths[2]
    found = timeline.for_folder(engine_dir / "post")
    result = engine_dir / "test.wav"
    result.write_bytes(b"plain" if found is None else b"timeline")
    return result


def _assert_no_result(folder, region):
    child_dir = folder if region else folder / "preset_local"
    assert not (child_dir / two_pass_presets.RESULT_NAME).exists()
    assert two_pass_reuse.read_marker(child_dir / "cathar") is None


def _prepared_input(folder, name):
    if name in (timeline.ANALYSIS_NAME, timeline.SEGMENTS_NAME):
        return folder.parent.parent / name
    return (folder if name == timeline.FILE_NAME else folder.parent) / name


@pytest.mark.parametrize("region", [False, True])
@pytest.mark.parametrize("setting", ["two_pass_tracked_print", "two_pass_control_curves"])
@pytest.mark.parametrize("missing", [timeline.FILE_NAME, timeline.ANALYSIS_NAME, timeline.SEGMENTS_NAME, wow_warp.WARP_NAME])
@pytest.mark.parametrize("late", [False, True])
def test_child_fails_when_prepared_input_vanishes(tmp_path, monkeypatch, region, setting, missing, late):
    folder = _prepare_child(tmp_path, monkeypatch, region, True)
    work = folder.parent.parent
    timeline.write(work, work, [(0, RATE, 0)])  # A stale ancestor must never stand in for the render.
    path = _prepared_input(folder, missing)
    started = []

    def lose_input(child, overlay):
        load_child_config(child, overlay)
        if not late:
            path.rename(path.with_suffix(".held"))

    def stage(*args):
        started.append(True)
        path.rename(path.with_suffix(".held"))
        return _read_stage(*args)

    _child_runner(monkeypatch, lose_input)
    monkeypatch.setattr(two_pass, "_chain", stage)
    with pytest.raises(memory_guard.VanishedWorkFile) as failure:
        _run_child(folder, region, {setting: True})
    assert failure.value.__cause__.returncode == two_pass_presets.EXIT_MISSING_WORK_FILE
    assert bool(started) is late
    _assert_no_result(folder, region)


@pytest.mark.parametrize("region", [False, True])
@pytest.mark.parametrize("missing", [timeline.ANALYSIS_NAME, timeline.SEGMENTS_NAME])
def test_cached_child_receipt_rechecks_timeline_inputs(tmp_path, monkeypatch, region, missing):
    folder = _prepare_child(tmp_path, monkeypatch, region, False)
    _child_runner(monkeypatch)
    monkeypatch.setattr(two_pass, "_chain", _read_stage)
    assert _run_child(folder, region, {"two_pass_tracked_print": True}).read_bytes() == b"timeline"
    _prepared_input(folder, missing).unlink()
    monkeypatch.setattr(utils, "run_command_with_progress", lambda *_a, **_k: pytest.fail("child reran"))
    with pytest.raises(memory_guard.VanishedWorkFile, match="missing timeline input"):
        _run_child(folder, region, {"two_pass_tracked_print": True})


@pytest.mark.parametrize("late", [False, True])
def test_in_process_render_fails_when_its_timeline_vanishes(tmp_path, monkeypatch, late):
    folder = _prepare_child(tmp_path, monkeypatch, False, False)
    work = folder.parent.parent
    path = timeline.write(folder, work, [(0, RATE, 0)])
    source = _wav(folder / "source.wav", np.zeros(RATE))
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_TRACKED_PRINT", True)
    started = []

    def stage(*args):
        started.append(True)
        path.rename(path.with_suffix(".held"))
        return _read_stage(*args)

    if not late:
        path.rename(path.with_suffix(".held"))
    monkeypatch.setattr(two_pass, "_chain", stage)
    failure = FileNotFoundError if late else memory_guard.VanishedWorkFile
    with memory_guard.guarding(work), pytest.raises(failure):
        two_pass._render_now(source, folder, "cathar", {}, 1.0)
    assert bool(started) is late


@pytest.mark.parametrize("region", [False, True])
@pytest.mark.parametrize("enabled,warped", [(False, False), (True, False), (True, True)])
def test_child_requires_only_requested_inputs(tmp_path, monkeypatch, region, enabled, warped):
    folder = _prepare_child(tmp_path, monkeypatch, region, warped)
    _child_runner(monkeypatch)
    monkeypatch.setattr(two_pass, "_chain", _read_stage)
    result = _run_child(folder, region, {"two_pass_tracked_print": enabled})
    assert result.read_bytes() == (b"timeline" if enabled else b"plain")
    assert (folder / timeline.FILE_NAME).is_file() is enabled
