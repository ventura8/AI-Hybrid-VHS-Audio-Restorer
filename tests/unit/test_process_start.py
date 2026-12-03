"""A process Windows could not start for want of commit (0xC0000142): waited for, retried, never a skipped stage."""

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import restore_audio_hybrid as app
from modules import batch_free_memory as bfm
from modules import batch_parent, memory_guard, process_start, utils
from scripts import confirm_presets_holdout as holdout
from scripts import confirm_presets_plumbing as plumbing
from scripts import confirm_presets_resume as resume
from scripts import confirm_two_pass_presets as driver

UNSIGNED, SIGNED = 3221225794, -1073741502


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(process_start, "_seen", [])
    monkeypatch.setattr(process_start, "_file", [])
    monkeypatch.setattr(process_start, "free_commit_gb", lambda: 100.0)
    monkeypatch.delenv(batch_parent.PARENT_ENV, raising=False)


def _codes(*codes):
    """A `start` returning `codes` in turn, with its call count."""
    queue = list(codes)
    calls = []

    def start():
        calls.append(1)
        return queue.pop(0)

    return start, calls


def test_both_spellings_of_the_status_are_a_start_failure():
    assert process_start.is_start_failure_code(UNSIGNED) and process_start.is_start_failure_code(SIGNED)
    assert not process_start.is_start_failure_code(1) and not process_start.is_start_failure_code(None)
    assert process_start.is_transient_exit(process_start.EXIT_RESOURCE) and not process_start.is_transient_exit(0)


def test_the_status_is_read_through_the_cause():
    try:
        try:
            raise subprocess.CalledProcessError(SIGNED, ["ffmpeg"])
        except subprocess.CalledProcessError as inner:
            raise RuntimeError("stage failed") from inner
    except RuntimeError as outer:
        assert process_start.is_start_failure(outer)
    assert not process_start.is_start_failure(subprocess.CalledProcessError(1, ["ffmpeg"]))


def test_a_start_failure_is_retried_after_the_backoff():
    start, calls = _codes(UNSIGNED, SIGNED, 0)
    sleeps, logs = [], []
    assert process_start.retrying(start, "ffmpeg", log=logs.append, sleep=sleeps.append) == 0
    assert len(calls) == 3 and sum(sleeps) == process_start.BACKOFF_S * 2 and len(logs) == 2
    assert max(sleeps) <= process_start.STEP_S
    assert not process_start.seen()


def test_retries_are_bounded_and_only_a_failed_file_is_noted():
    start, calls = _codes(*[UNSIGNED] * 10)
    assert process_start.retrying(start, "ffmpeg", log=lambda text: None, sleep=lambda s: None) == UNSIGNED
    assert len(calls) == process_start.RETRIES + 1 and not process_start.seen() and not process_start._file


def test_an_ordinary_failure_is_not_retried():
    start, calls = _codes(1)
    assert process_start.retrying(start, "ffmpeg", sleep=lambda s: None) == 1
    assert len(calls) == 1 and not process_start.seen()


def test_a_raised_start_failure_is_retried_then_raised():
    def start():
        raise subprocess.CalledProcessError(UNSIGNED, ["ffmpeg"])

    with pytest.raises(subprocess.CalledProcessError):
        process_start.retrying(start, "ffmpeg", log=lambda text: None, sleep=lambda s: None)
    assert not process_start.seen()


def test_a_raised_ordinary_failure_is_raised_at_once():
    def start():
        raise subprocess.CalledProcessError(2, ["ffmpeg"])

    with pytest.raises(subprocess.CalledProcessError):
        process_start.retrying(start, "ffmpeg", sleep=pytest.fail)
    assert not process_start.seen()


def test_wait_for_commit_polls_until_the_commit_frees():
    readings, sleeps = iter([1.0, 2.0, 50.0]), []
    assert process_start.wait_for_commit(10.0, sleep=sleeps.append, read=lambda: next(readings))
    assert sum(sleeps) == process_start.POLL_S * 2 and max(sleeps) <= process_start.STEP_S


def test_wait_for_commit_is_bounded():
    now = [0.0]

    def sleep(seconds):
        now[0] += seconds

    assert not process_start.wait_for_commit(10.0, sleep=sleep, clock=lambda: now[0], read=lambda: 1.0)
    assert now[0] >= process_start.COMMIT_WAIT_S


def test_unknown_commit_does_not_wait():
    assert process_start.wait_for_commit(10.0, sleep=pytest.fail, read=lambda: None)


def test_free_commit_reads_the_headroom(monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(bfm, "free_gb", lambda: (8.0, 3.0))
    assert process_start.free_commit_gb() == 3.0
    monkeypatch.setattr(bfm, "free_gb", lambda: None)
    assert process_start.free_commit_gb() is None


def test_a_start_failure_is_never_skipped_as_a_stage(monkeypatch):
    monkeypatch.delenv(memory_guard.BATCH_CHILD_ENV, raising=False)
    with pytest.raises(subprocess.CalledProcessError):
        memory_guard.reraise_unrecoverable(subprocess.CalledProcessError(UNSIGNED, ["ffmpeg"]))
    assert process_start._file and not process_start.seen()
    process_start.end_file(False)
    assert process_start.seen() and not process_start._file
    memory_guard.reraise_unrecoverable(subprocess.CalledProcessError(1, ["ffmpeg"]))


def test_run_command_with_progress_retries_a_start_failure(monkeypatch):
    statuses = [UNSIGNED, 0]

    def once(cmd, env, description, total_duration, timeout):
        if statuses.pop(0):
            raise subprocess.CalledProcessError(UNSIGNED, cmd)

    monkeypatch.setattr(utils, "_run_command_once", once)
    monkeypatch.setattr(process_start.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(utils, "log_msg", lambda *args, **kwargs: None)
    utils.run_command_with_progress(["ffmpeg", "-i", "x"])
    assert not statuses


def test_the_app_exits_resource_when_a_command_never_started():
    assert app._exit_status([]) == app.EXIT_OK
    assert app._exit_status(["a"]) == app.EXIT_TASKS_FAILED
    process_start.note_failed_file()
    assert app._exit_status(["a"]) == process_start.EXIT_RESOURCE


def test_a_child_that_could_not_start_is_started_again(monkeypatch, tmp_path):
    codes = [UNSIGNED, 0]
    monkeypatch.setattr(app, "_child_status", lambda *args: codes.pop(0))
    monkeypatch.setattr(process_start.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(app, "_say", lambda text: None)
    assert app._restore_in_child(Path("a.mp4"), tmp_path) == 0 and not codes


def test_child_status_runs_the_child(monkeypatch, tmp_path):
    monkeypatch.setattr(app.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=SIGNED))
    with open(tmp_path / "log", "w", encoding="utf-8") as log:
        assert app._child_status(Path("a.mp4"), tmp_path, True, log) == SIGNED


def test_a_file_short_of_commit_is_restored_alone_once_more(monkeypatch, tmp_path):
    codes = {"a.mp4": [process_start.EXIT_RESOURCE, 0], "b.mp4": [1], "c.mp4": [process_start.EXIT_RESOURCE] * 2}
    monkeypatch.setattr(app, "_restore_in_child", lambda path, log_dir, alone: codes[path.name].pop(0))
    monkeypatch.setattr(process_start, "wait_for_commit", lambda: True)
    failed = app._retry_alone([Path("a.mp4"), Path("b.mp4"), Path("c.mp4")], tmp_path)
    assert failed == ["b.mp4", "c.mp4"] and process_start.seen()


def test_the_start_gate_needs_free_commit_beside_free_ram(monkeypatch):
    monkeypatch.setattr(bfm, "free_gb", lambda: (40.0, 2.0))
    assert not bfm.fits(10.0)
    monkeypatch.setattr(bfm, "free_gb", lambda: (2.0, 40.0))
    assert not bfm.fits(10.0)
    monkeypatch.setattr(bfm, "free_gb", lambda: (40.0, 40.0))
    assert bfm.fits(10.0) and not bfm.fits(10.0, reserved_gb=30.0)


def test_plumbing_run_retries_a_scorer_that_could_not_start(monkeypatch, tmp_path):
    codes, logs = [UNSIGNED, 0], []
    monkeypatch.setattr(plumbing.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=codes.pop(0)))
    monkeypatch.setattr(process_start.time, "sleep", lambda seconds: None)
    ctx = SimpleNamespace(env={}, log=logs.append)
    assert plumbing.run(ctx, ["python", "-m", "scripts.confirm_trips"], tmp_path, tmp_path / "out.txt", fresh=True) == 0
    assert (tmp_path / "out.txt").read_text(encoding="utf-8").count("$ python") == 2 and logs


def test_nothing_scored_writes_no_summary_and_removes_a_stale_one(tmp_path):
    path = tmp_path / "ia_summary.json"
    path.write_text("{}", encoding="utf-8")
    assert not plumbing.write_summary(path, 5, 0) and not path.exists()
    assert plumbing.write_summary(path, 5, 1) and path.exists()
    assert plumbing.write_summary(tmp_path / "empty_summary.json", 0, 0)


def test_write_verdict_leaves_an_unscored_step_incomplete(tmp_path):
    logs = []
    ctx = SimpleNamespace(log=logs.append)
    assert driver.write_verdict(ctx, [], 18, tmp_path / "local_verdict.json") is None
    assert not (tmp_path / "local_verdict.json").exists() and "0 of 18" in logs[0]


def _render_ctx(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for name in ("a", "b"):
        (src / f"{name}.mkv").write_bytes(b"x")
    return SimpleNamespace(python="python", night=tmp_path, render_failures=[], log=lambda text: None)


def test_a_render_short_of_commit_resumes_the_missing_files(monkeypatch, tmp_path):
    ctx, folder, batches = _render_ctx(tmp_path), tmp_path / "cand", []

    def run(ctx, cmd, cwd, out, progress=None):
        names = [Path(str(arg)).stem for arg in cmd[2:]]
        batches.append(names)
        (folder / f"{names[0]}{driver.SUFFIX}.mkv").write_bytes(b"y")
        return process_start.EXIT_RESOURCE if len(batches) == 1 else 0

    monkeypatch.setattr(driver, "run", run)
    monkeypatch.setattr(process_start.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(process_start, "wait_for_commit", lambda: True)
    driver.render_folder(ctx, folder, tmp_path, "cfg", ["a", "b"])
    assert batches == [["a", "b"], ["b"]] and not ctx.render_failures


def test_a_render_that_stays_short_of_commit_is_recorded(monkeypatch, tmp_path):
    ctx, folder = _render_ctx(tmp_path), tmp_path / "cand"
    monkeypatch.setattr(driver, "run", lambda *args, **kwargs: SIGNED)
    monkeypatch.setattr(process_start.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(process_start, "wait_for_commit", lambda: True)
    driver.render_folder(ctx, folder, tmp_path, "cfg", ["a"])
    assert ctx.render_failures == ["cand"]


def test_a_resume_with_nothing_left_ends_the_retries(monkeypatch, tmp_path):
    ctx, folder = _render_ctx(tmp_path), tmp_path / "cand"
    monkeypatch.setattr(driver, "run", lambda *args, **kwargs: process_start.EXIT_RESOURCE)
    monkeypatch.setattr(process_start.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(process_start, "wait_for_commit", lambda: True)
    stages = [[]]
    monkeypatch.setattr(driver, "_stage_inputs", lambda *args: stages.pop(0))
    driver.render_folder(ctx, folder, tmp_path, "cfg", ["a"])
    assert not ctx.render_failures


def test_an_unscored_holdout_writes_nothing_and_runs_no_confirm_trips(monkeypatch, tmp_path):
    monkeypatch.setattr(holdout, "holdout_names", lambda *args: ["a"])
    monkeypatch.setattr(driver, "proof_key", lambda *args: "k")
    monkeypatch.setattr(driver, "render_folder", lambda *args, **kwargs: None)
    monkeypatch.setattr(driver, "candidate_config", lambda *args: "cfg")
    monkeypatch.setattr(driver, "confirm_trips", pytest.fail)
    ctx = SimpleNamespace(candidate=tmp_path, log=lambda text: None, split=None)
    args = SimpleNamespace(holdout_root=str(tmp_path), only=None, max_clips=0)
    holdout.step_holdout(ctx, tmp_path, [], args)
    assert not (tmp_path / "heldout_summary.json").exists()
