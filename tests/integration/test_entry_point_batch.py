"""The parallel batch of the entry point: files `batch_jobs` at a time, each in a child interpreter."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import restore_audio_hybrid

HOST = {"cores": 16, "ram_gb": 61.6, "vram_gb": 31.8}


@pytest.fixture(autouse=True)
def _ample_free_memory():
    """The free-memory start gate reads ample memory, so these tests never wait on the machine's own load."""
    with patch("modules.batch_free_memory.free_gb", return_value=(1000.0, 1000.0)):
        yield


def test_process_files_runs_sequentially_when_jobs_is_one():
    files = [Path("a.mp4"), Path("b.mp4")]
    with (
        patch("restore_audio_hybrid.process_hybrid_audio") as process,
        patch("restore_audio_hybrid._run_parallel_batch") as parallel,
        patch("restore_audio_hybrid.batch_jobs.machine", return_value=HOST),
    ):
        restore_audio_hybrid._process_files(files, "GPU", jobs=1)
    assert process.call_count == 2
    parallel.assert_not_called()


def test_process_files_uses_children_for_several_files_and_several_jobs(monkeypatch):
    monkeypatch.setattr(restore_audio_hybrid, "TWO_PASS_ENABLE", False)
    files = [Path("a.mp4"), Path("b.mp4")]
    with (
        patch("restore_audio_hybrid.process_hybrid_audio") as process,
        patch("restore_audio_hybrid._run_parallel_batch") as parallel,
        patch("restore_audio_hybrid.batch_jobs.machine", return_value=HOST) as machine,
    ):
        restore_audio_hybrid._process_files(files, "GPU", jobs=3)
        restore_audio_hybrid._process_files(files[:1], "GPU", jobs=3)
    parallel.assert_called_once_with(files, 2, HOST)
    assert process.call_count == 1
    machine.assert_called_once()


def test_auto_sizes_the_batch_to_the_hardware(capsys, monkeypatch):
    monkeypatch.setattr("modules.config.TWO_PASS_ENABLE", False)
    monkeypatch.setattr(restore_audio_hybrid, "TWO_PASS_ENABLE", False)
    monkeypatch.setattr(restore_audio_hybrid, "BATCH_JOBS", "auto")
    monkeypatch.setattr(restore_audio_hybrid, "PROCESS_MODE", "auto")
    assert restore_audio_hybrid._batch_job_count(18, HOST) == 5
    assert "batch_jobs auto: up to 5 at a time for auto (16 physical cores, 62 GB RAM, 32 GB GPU memory)" in capsys.readouterr().out
    assert restore_audio_hybrid._batch_job_count(18, HOST, 8) == 8
    assert "capped at 8" in capsys.readouterr().out


def test_two_pass_restores_the_batch_one_file_at_a_time(capsys, monkeypatch):
    monkeypatch.setattr(restore_audio_hybrid, "TWO_PASS_ENABLE", True)
    monkeypatch.setattr(restore_audio_hybrid, "PROCESS_MODE", "auto")
    assert restore_audio_hybrid._batch_job_count(18, HOST, "auto") == 1
    assert "up to 1 at a time" in capsys.readouterr().out
    assert restore_audio_hybrid._batch_job_count(18, HOST, 4) == 1


def _parallel(tmp_path, monkeypatch, codes, durations=None, host=HOST, jobs=2):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(restore_audio_hybrid, "BATCH_LOG_DIR", tmp_path / "app" / "logs")
    monkeypatch.setattr(restore_audio_hybrid, "PROCESS_MODE", "auto")
    (tmp_path / "app").mkdir()
    files = [Path(name) for name in codes]
    calls = []

    def child(path, _log_dir, alone=False, retry=False):
        calls.append((path.name, alone) if not retry else (path.name, "side"))
        return codes[path.name][min(len(codes[path.name]) - 1, 2)] if retry else codes[path.name][1 if alone else 0]

    durations = durations or {}
    with (
        patch("restore_audio_hybrid._restore_in_child", side_effect=child),
        patch("restore_audio_hybrid.get_video_duration_sec", side_effect=lambda path: durations.get(path.name, 600.0)),
    ):
        failed = restore_audio_hybrid._run_parallel_batch(files, jobs, host)
    return failed, calls


def test_run_parallel_batch_retries_a_failed_file_alone(tmp_path, capsys, monkeypatch):
    failed, calls = _parallel(tmp_path, monkeypatch, {"a.mp4": (0, 0), "b.mp4": (1, 0), "c.mp4": (0, 0)})
    out = capsys.readouterr().out
    assert failed == []
    assert [call for call in calls if call[1]] == [("b.mp4", True)]
    assert "3 files, up to 2 at a time" in out


def test_a_single_failed_file_skips_the_side_by_side_retry(tmp_path, capsys, monkeypatch):
    _parallel(tmp_path, monkeypatch, {"a.mp4": (0, 0), "b.mp4": (1, 0), "c.mp4": (0, 0)})
    out = capsys.readouterr().out
    assert "1 files still failing; restoring each again on its own" in out
    assert "side by side" not in out


def test_run_parallel_batch_retries_several_failed_files_side_by_side(tmp_path, capsys, monkeypatch):
    codes = {"a.mp4": (1, 0, 0), "b.mp4": (1, 0, 1), "c.mp4": (0, 0)}
    failed, calls = _parallel(tmp_path, monkeypatch, codes)
    out = capsys.readouterr().out
    assert failed == []
    assert sorted(call for call in calls if call[1] == "side") == [("a.mp4", "side"), ("b.mp4", "side")]
    assert [call for call in calls if call[1] is True] == [("b.mp4", True)]
    assert "2 files failed beside the other jobs; restoring them again side by side as RAM allows." in out


def test_admitted_child_passes_the_retry_on(tmp_path):
    gate = restore_audio_hybrid.batch_jobs.MemoryGate(20.0)
    with patch("restore_audio_hybrid._restore_in_child", return_value=0) as child:
        restore_audio_hybrid._admitted_child(Path("a.mp4"), 1.0, gate, tmp_path, None, True)
    child.assert_called_once_with(Path("a.mp4"), tmp_path, retry=True)


def test_run_parallel_batch_logs_beside_the_application(tmp_path, monkeypatch):
    _parallel(tmp_path, monkeypatch, {"a.mp4": (0, 0), "b.mp4": (0, 0)})
    assert (tmp_path / "app" / "logs").is_dir()
    assert not (tmp_path / "logs").exists()


def test_run_parallel_batch_reports_a_file_that_fails_alone_too(tmp_path, capsys, monkeypatch):
    failed, _calls = _parallel(tmp_path, monkeypatch, {"a.mp4": (0, 0), "b.mp4": (1, 1)})
    assert failed == ["b.mp4"]
    assert "1 of 2 files failed: b.mp4" in capsys.readouterr().out


def test_run_parallel_batch_starts_the_longest_tape_first(tmp_path, monkeypatch):
    durations = {"short.mp4": 300.0, "long.mp4": 7900.0, "mid.mp4": 1500.0}
    _failed, calls = _parallel(tmp_path, monkeypatch, dict.fromkeys(durations, (0, 0)), durations, jobs=1)
    assert [name for name, _alone in calls] == ["long.mp4", "mid.mp4", "short.mp4"]


def test_admitted_child_holds_its_memory_while_it_runs(tmp_path):
    gate, seen = restore_audio_hybrid.batch_jobs.MemoryGate(20.0), []
    with patch("restore_audio_hybrid._restore_in_child", side_effect=lambda *_a: seen.append(gate.used_gb) or 0):
        assert restore_audio_hybrid._admitted_child(Path("a.mp4"), 12.0, gate, tmp_path) == 0
    assert seen == [12.0]
    assert gate.used_gb == 0.0


def _restore_one_in_child(tmp_path, alone=False):
    completed = MagicMock(returncode=0)
    with patch("restore_audio_hybrid.subprocess.run", return_value=completed) as run:
        code = restore_audio_hybrid._restore_in_child(Path("tape one.mov"), tmp_path, alone=alone)
    return code, run.call_args


def test_restore_in_child_marks_a_batch_child_and_not_a_retry(tmp_path, monkeypatch):
    monkeypatch.setenv(restore_audio_hybrid.BATCH_CHILD_ENV, "1")
    _code, call = _restore_one_in_child(tmp_path)
    assert call.kwargs["env"][restore_audio_hybrid.BATCH_CHILD_ENV] == "1"
    _code, call = _restore_one_in_child(tmp_path, alone=True)
    assert restore_audio_hybrid.BATCH_CHILD_ENV not in call.kwargs["env"]
    assert restore_audio_hybrid.batch_parent.alive(call.kwargs["env"][restore_audio_hybrid.batch_parent.PARENT_ENV])
    assert (tmp_path / "tape one.retry.log").exists()


def test_a_side_by_side_retry_stays_a_batch_child_with_the_retry_log(tmp_path):
    completed = MagicMock(returncode=0)
    with patch("restore_audio_hybrid.subprocess.run", return_value=completed) as run:
        restore_audio_hybrid._restore_in_child(Path("tape two.mov"), tmp_path, retry=True)
    assert run.call_args.kwargs["env"][restore_audio_hybrid.BATCH_CHILD_ENV] == "1"
    assert (tmp_path / "tape two.retry.log").exists()


def test_restore_in_child_runs_this_entry_point_on_one_file(tmp_path):
    code, call = _restore_one_in_child(tmp_path)
    cmd = call[0][0]
    assert code == 0
    assert cmd[0] == sys.executable
    assert cmd[1].endswith("restore_audio_hybrid.py")
    assert cmd[2] == "tape one.mov"


def test_restore_in_child_detaches_stdin_and_keeps_a_log(tmp_path, capsys):
    _code, call = _restore_one_in_child(tmp_path)
    assert call.kwargs["stdin"] is restore_audio_hybrid.subprocess.DEVNULL
    assert (tmp_path / "tape one.log").exists()
    assert "done" in capsys.readouterr().out


def test_restore_in_child_reports_a_failure_code(tmp_path, capsys):
    with patch("restore_audio_hybrid.subprocess.run", return_value=MagicMock(returncode=3)):
        assert restore_audio_hybrid._restore_in_child(Path("x.mp4"), tmp_path) == 3
    assert "FAILED (3)" in capsys.readouterr().out
