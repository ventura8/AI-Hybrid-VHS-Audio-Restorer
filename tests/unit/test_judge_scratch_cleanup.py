"""A judge scratch folder Windows will not delete while a memmap is mapped: the judge retries and warns
(`hygiene.remove_scratch`), the work directory's sweep removes an earlier process's leftover
(`hygiene.sweep_judge_scratch`), and a group re-render clears around one it cannot remove (`two_pass_stamps.fresh_dir`)."""

import os
import shutil
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from modules import hygiene, two_pass_stamps
from modules.ear import judge, judge_memo

HELD = "held.f32"


def _scratch(parent, name="x", age_s=3600.0):
    folder = Path(parent) / f"{hygiene.JUDGE_SCRATCH_PREFIX}{name}"
    folder.mkdir(parents=True)
    (folder / "1.f32").write_bytes(b"\0" * 8)
    stamp = time.time() - age_s
    os.utime(folder, (stamp, stamp))
    return folder


def test_remove_scratch_collects_and_removes(tmp_path):
    folder = _scratch(tmp_path)
    with patch.object(hygiene.gc, "collect") as collect:
        assert hygiene.remove_scratch(folder)
    collect.assert_called_once()
    assert not folder.exists()


def test_remove_scratch_warns_when_the_folder_stays(tmp_path):
    folder = _scratch(tmp_path)
    with patch.object(hygiene, "remove_tree", return_value=False) as remove, patch.object(hygiene, "log_msg") as log:
        assert not hygiene.remove_scratch(folder, attempts=4, delay_s=0.0)
    remove.assert_called_once_with(folder, attempts=4, delay_s=0.0)
    assert log.call_args.kwargs["level"] == "WARNING"
    assert folder.name in log.call_args.args[0]


def test_judge_warns_and_returns_when_its_scratch_stays(tmp_path):
    rate = 44100
    mono = (0.1 * np.sin(np.arange(20 * rate) * 0.05)).astype(np.float32)
    src, out = tmp_path / "s.wav", tmp_path / "o.wav"
    sf.write(str(src), mono, rate, subtype="FLOAT")
    sf.write(str(out), mono, rate, subtype="FLOAT")
    judge_memo.clear()
    with patch.object(hygiene, "remove_tree", return_value=False), patch.object(hygiene, "log_msg") as log:
        verdict = judge.judge(src, out)
    judge_memo.clear()
    assert verdict.readings is not None
    assert log.call_args.kwargs["level"] == "WARNING"
    leftovers = list(tmp_path.glob(judge.SCRATCH_PREFIX + "*"))
    assert len(leftovers) == 1
    shutil.rmtree(leftovers[0])


def test_the_sweep_removes_only_an_earlier_process_scratch(tmp_path):
    old = _scratch(tmp_path / "group_00", "old")
    new = _scratch(tmp_path, "new", age_s=-60.0)
    nested = _scratch(old, "inner")
    os.utime(old, (time.time() - 3600.0,) * 2)
    assert (set(hygiene.judge_scratch_dirs(tmp_path)), (nested not in hygiene.judge_scratch_dirs(tmp_path))) == ({old, new}, True)
    # The process start is pinned between the two folders' times: a long suite outlives the hour `old` is aged by.
    with patch.object(hygiene, "_process_start", return_value=time.time() - 60.0):
        assert not hygiene.sweep_partials(tmp_path)
    assert not old.exists()
    assert new.exists()


def test_the_sweep_keeps_a_locked_scratch(tmp_path):
    held = _scratch(tmp_path)
    with patch.object(hygiene, "remove_scratch", return_value=False):
        assert not hygiene.sweep_judge_scratch(tmp_path)
    assert held.exists()


def test_the_sweep_skips_a_scratch_gone_meanwhile(tmp_path):
    assert not hygiene._modified_before(tmp_path / "gone", time.time())
    assert hygiene.judge_scratch_dirs(tmp_path / "missing") == []


def test_the_process_start_is_in_the_past():
    assert 0.0 < hygiene._process_start() <= time.time()


def _locked_unlink(real):
    def unlink(path, *args, **kwargs):
        if Path(path).name == HELD:
            raise PermissionError(13, "mapped", str(path))
        return real(path, *args, **kwargs)

    return unlink


def test_fresh_dir_clears_around_a_scratch_it_cannot_remove(tmp_path):
    folder = tmp_path / "group_00"
    scratch = _scratch(folder / "deep")
    (scratch / HELD).write_bytes(b"\0" * 8)
    (folder / "render.wav").write_bytes(b"old")
    (folder / "other").mkdir()
    (folder / "other" / "stage.wav").write_bytes(b"old")
    with patch.object(hygiene, "remove_scratch", return_value=False), patch.object(os, "unlink", _locked_unlink(os.unlink)):
        assert two_pass_stamps.fresh_dir(folder, "new") == folder
    assert (scratch / HELD).exists()
    assert not (folder / "render.wav").exists()
    assert (bool((folder / "other").exists()), (folder / two_pass_stamps.FINGERPRINT).read_text(encoding="utf-8")) == (False, "new")


def test_fresh_dir_still_raises_on_any_other_content(tmp_path):
    folder = tmp_path / "group_00"
    folder.mkdir()
    (folder / HELD).write_bytes(b"\0" * 8)
    with patch.object(os, "unlink", _locked_unlink(os.unlink)), pytest.raises(PermissionError):
        two_pass_stamps.fresh_dir(folder, "new")


def test_fresh_dir_removes_a_scratch_it_can(tmp_path):
    folder = tmp_path / "group_00"
    _scratch(folder)
    (folder / two_pass_stamps.FINGERPRINT).write_text("old", encoding="utf-8")
    two_pass_stamps.fresh_dir(folder, "new")
    assert [path.name for path in folder.iterdir()] == [two_pass_stamps.FINGERPRINT]


def test_holds_names_the_scratch_its_contents_and_its_ancestors(tmp_path):
    scratch = tmp_path / "a" / ".judge_scratch_x"
    assert two_pass_stamps._holds(scratch, scratch)
    assert two_pass_stamps._holds(scratch / "1.f32", scratch)
    assert two_pass_stamps._holds(tmp_path / "a", scratch)
    assert not two_pass_stamps._holds(tmp_path / "b", scratch)
