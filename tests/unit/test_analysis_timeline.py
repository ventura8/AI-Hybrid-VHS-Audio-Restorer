"""Resolve analysis files within the job and fail when they go missing."""

import numpy as np
import pytest

from modules import analysis_timeline as timeline
from modules import two_pass
from tests.unit.test_two_pass import RATE, _wav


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
