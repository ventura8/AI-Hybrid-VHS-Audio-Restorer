"""The entry point's batch paths added in v1.5.1, with the restoration and the children mocked."""

from pathlib import Path
from types import SimpleNamespace

import restore_audio_hybrid as app


def test_run_restoration_returns_the_dependency_failure(monkeypatch):
    monkeypatch.setattr(app.batch_parent, "start_watchdog", lambda stop: None)
    monkeypatch.setattr(app, "select_ear_listener", lambda: None)
    monkeypatch.setattr(app, "run_init_sequence", lambda: ("cpu", "gpu"))
    monkeypatch.setattr(app, "_dependency_failure", lambda: app.EXIT_NOTHING_RAN)
    assert app._run_restoration() == app.EXIT_NOTHING_RAN


def test_batch_job_count_names_a_cap(monkeypatch, capsys):
    monkeypatch.setattr(app.batch_jobs, "job_count", lambda *args: 3)
    monkeypatch.setattr(app.batch_jobs, "two_pass_job_count", lambda count, *args: count - 1)
    monkeypatch.setattr(app.batch_jobs, "describe", lambda host: "host")
    assert app._batch_job_count(4, object(), 3) == 2
    assert "capped at 3" in capsys.readouterr().out


def test_restore_in_this_process_tracks_each_file(monkeypatch):
    calls = []
    monkeypatch.setattr(app, "get_video_duration_sec", lambda path: 2.0)
    monkeypatch.setattr(app.run_status, "begin", lambda durations: calls.append(("begin", durations)))
    monkeypatch.setattr(app.run_status, "begin_file", lambda index: calls.append(("file", index)))
    monkeypatch.setattr(app.run_status, "end_file", lambda: calls.append("end"))
    monkeypatch.setattr(app.separator_cache, "release", lambda: calls.append("release"))
    monkeypatch.setattr(app, "process_hybrid_audio", lambda path, gpu, target_output_dir: path.name == "a.mp4")
    failed = app._restore_in_this_process([Path("a.mp4"), Path("b.mp4")], "gpu")
    assert failed == ["b.mp4"]
    assert calls[0] == ("begin", [2.0, 2.0])
    assert calls.count("release") == 2
    assert calls.count("end") == 2


def test_parallel_batch_retries_side_by_side_then_alone(monkeypatch, tmp_path):
    files = [Path("a.mp4"), Path("b.mp4"), Path("c.mp4")]
    monkeypatch.setattr(app, "_batch_log_dir", lambda: tmp_path)
    monkeypatch.setattr(app, "_run_admitted", lambda chosen, *args, **kwargs: {path: int(path.name != "a.mp4") for path in chosen})
    solo = []
    monkeypatch.setattr(app, "_restore_in_child", lambda path, log_dir, alone=False: solo.append(path.name) or 1)
    assert app._run_parallel_batch(files, 2) == ["b.mp4", "c.mp4"]
    assert solo == ["b.mp4", "c.mp4"]


def test_retry_side_by_side_passes_a_single_failure_through():
    one = [Path("a.mp4")]
    assert app._retry_side_by_side(one, 2, None, None) is one


def test_run_admitted_runs_longest_first(monkeypatch, tmp_path):
    files = [Path("short.mp4"), Path("long.mp4")]
    monkeypatch.setattr(app.batch_jobs, "machine", lambda: SimpleNamespace())
    monkeypatch.setattr(app, "get_video_duration_sec", lambda path: 100.0 if path.name == "long.mp4" else None)
    monkeypatch.setattr(app.batch_jobs, "file_ram_gb", lambda mode, seconds: seconds)
    monkeypatch.setattr(app.batch_jobs, "ram_budget_gb", lambda host: 1000.0)
    started = []
    monkeypatch.setattr(app, "_restore_in_child", lambda path, log_dir, retry=False: started.append((path.name, retry)) or 0)
    monkeypatch.setattr(app.batch_free_memory.Admission, "admit", lambda self, *args: None)
    monkeypatch.setattr(app.batch_free_memory.Admission, "release", lambda self, path: None)
    codes = app._run_admitted(files, 1, None, tmp_path, retry=True)
    assert codes == {Path("long.mp4"): 0, Path("short.mp4"): 0}
    assert started == [("long.mp4", True), ("short.mp4", True)]


def test_retry_alone_with_nothing_failed():
    assert app._retry_alone([], None) == []


def test_child_env_alone_drops_the_batch_mark(monkeypatch, tmp_path):
    monkeypatch.setenv(app.BATCH_CHILD_ENV, "1")
    monkeypatch.setattr(app.batch_parent, "token", lambda: "tok")
    env = app._child_env(Path("a.mp4"), tmp_path, alone=True)
    assert app.BATCH_CHILD_ENV not in env
    assert env[app.run_status.PROGRESS_ENV] == str(app.progress_path(tmp_path, Path("a.mp4")))
    assert app._child_env(Path("a.mp4"), tmp_path, alone=False)[app.BATCH_CHILD_ENV] == "1"
