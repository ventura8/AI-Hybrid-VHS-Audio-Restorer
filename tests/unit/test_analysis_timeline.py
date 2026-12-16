"""A job must fail when an analysis file named by its timeline has gone missing."""

import numpy as np
import pytest

from modules import analysis_timeline as timeline


@pytest.mark.parametrize("single", [True, False])
@pytest.mark.parametrize("missing", [timeline.ANALYSIS_NAME, timeline.SEGMENTS_NAME])
def test_a_missing_work_file_is_fatal(tmp_path, single, missing):
    work = tmp_path / ".temp_work_tape"
    folder = work if single else work / "two_pass" / "group_00"
    path = timeline.write(folder, work, [(0, 100, 0)])
    if missing == timeline.SEGMENTS_NAME:
        np.savez(work / timeline.ANALYSIS_NAME, meta=[1000, 100, 1], centres=[400], row_floor_db=[[-50]], row_level_db=[-30])
    else:
        (work / timeline.SEGMENTS_NAME).write_text('{"scenes": []}', encoding="utf-8")
    with pytest.raises(FileNotFoundError) as error:
        timeline.load(path)
    assert error.value.filename == str(work / missing)
