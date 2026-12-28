"""Second half of the tests of ``test_process_start`` (split to keep each file's maintainability index at or above 20)."""

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import restore_audio_hybrid as app
from modules import batch_free_memory as bfm
from modules import batch_parent, process_start, utils
from scripts import confirm_presets_holdout as holdout
from scripts import confirm_presets_plumbing as plumbing
from scripts import confirm_two_pass_presets as driver
from tests.unit.test_process_start import SIGNED, UNSIGNED, _render_ctx


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(process_start, "_seen", [])
    monkeypatch.setattr(process_start, "_file", [])
    monkeypatch.setattr(process_start, "free_commit_gb", lambda: 100.0)
    monkeypatch.delenv(batch_parent.PARENT_ENV, raising=False)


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
    assert app._restore_in_child(Path("a.mp4"), tmp_path) == 0
    assert not codes


def test_child_status_runs_the_child(monkeypatch, tmp_path):
    monkeypatch.setattr(app.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=SIGNED))
    with open(tmp_path / "log", "w", encoding="utf-8") as log:
        assert app._child_status(Path("a.mp4"), tmp_path, True, log) == SIGNED


def test_a_file_short_of_commit_is_restored_alone_once_more(monkeypatch, tmp_path):
    codes = {"a.mp4": [process_start.EXIT_RESOURCE, 0], "b.mp4": [1], "c.mp4": [process_start.EXIT_RESOURCE] * 2}
    monkeypatch.setattr(app, "_restore_in_child", lambda path, log_dir, alone: codes[path.name].pop(0))
    monkeypatch.setattr(process_start, "wait_for_commit", lambda: True)
    failed = app._retry_alone([Path("a.mp4"), Path("b.mp4"), Path("c.mp4")], tmp_path)
    assert failed == ["b.mp4", "c.mp4"]
    assert process_start.seen()


def test_the_start_gate_needs_free_commit_beside_free_ram(monkeypatch):
    monkeypatch.setattr(bfm, "free_gb", lambda: (40.0, 2.0))
    assert not bfm.fits(10.0)
    monkeypatch.setattr(bfm, "free_gb", lambda: (2.0, 40.0))
    assert not bfm.fits(10.0)
    monkeypatch.setattr(bfm, "free_gb", lambda: (40.0, 40.0))
    assert bfm.fits(10.0)
    assert not bfm.fits(10.0, reserved_gb=30.0)


def test_plumbing_run_retries_a_scorer_that_could_not_start(monkeypatch, tmp_path):
    codes, logs = [UNSIGNED, 0], []
    monkeypatch.setattr(plumbing.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=codes.pop(0)))
    monkeypatch.setattr(process_start.time, "sleep", lambda seconds: None)
    ctx = SimpleNamespace(env={}, log=logs.append)
    assert plumbing.run(ctx, ["python", "-m", "scripts.confirm_trips"], tmp_path, tmp_path / "out.txt", fresh=True) == 0
    assert (tmp_path / "out.txt").read_text(encoding="utf-8").count("$ python") == 2
    assert logs


def test_nothing_scored_writes_no_summary_and_removes_a_stale_one(tmp_path):
    path = tmp_path / "ia_summary.json"
    path.write_text("{}", encoding="utf-8")
    assert (bool(plumbing.write_summary(path, 5, 0)), bool(path.exists())) == (False, False)
    assert plumbing.write_summary(path, 5, 1)
    assert path.exists()
    assert plumbing.write_summary(tmp_path / "empty_summary.json", 0, 0)


def test_write_verdict_leaves_an_unscored_step_incomplete(tmp_path):
    logs = []
    ctx = SimpleNamespace(log=logs.append, step_failures=[])
    assert driver.write_verdict(ctx, [], 18, tmp_path / "local_verdict.json") is None
    assert not (tmp_path / "local_verdict.json").exists()
    assert "0 of 18" in logs[0]


def test_a_render_short_of_commit_retries_the_unverified_batch(monkeypatch, tmp_path):
    ctx, folder, batches = _render_ctx(tmp_path), tmp_path / "cand", []

    def run(ctx, cmd, cwd, out, progress=None):
        names = [Path(str(arg)).stem for arg in cmd[2:]]
        batches.append(names)
        for name in names:
            (folder / f"{name}{driver.SUFFIX}.mkv").write_bytes(b"y")
        return process_start.EXIT_RESOURCE if len(batches) == 1 else 0

    monkeypatch.setattr(driver, "run", run)
    monkeypatch.setattr(process_start.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(process_start, "wait_for_commit", lambda: True)
    driver.render_folder(ctx, folder, tmp_path, "cfg", ["a", "b"])
    assert batches == [["a", "b"], ["a", "b"]]
    assert not ctx.render_failures


def test_a_transient_retry_keeps_the_staged_source_snapshot(monkeypatch, tmp_path):
    ctx, folder, staged = _render_ctx(tmp_path), tmp_path / "cand", []

    def run(_ctx, cmd, cwd, _out, **_kwargs):
        staged.append((cwd / cmd[2]).read_bytes())
        (tmp_path / "src/a.mkv").write_bytes(b"replacement")
        (cwd / f"a{driver.SUFFIX}.mkv").write_bytes(staged[-1])
        return process_start.EXIT_RESOURCE if len(staged) == 1 else 0

    monkeypatch.setattr(driver, "run", run)
    monkeypatch.setattr(process_start.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(process_start, "wait_for_commit", lambda: True)
    driver.render_folder(ctx, folder, tmp_path, "cfg", ["a"])
    assert staged == [b"x", b"x"]
    assert not ctx.render_failures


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
    monkeypatch.setattr(driver, "_pending_names", lambda *args: stages.pop(0))
    driver.render_folder(ctx, folder, tmp_path, "cfg", ["a"])
    assert not ctx.render_failures


def test_an_unscored_holdout_writes_nothing_and_runs_no_confirm_trips(monkeypatch, tmp_path):
    monkeypatch.setattr(holdout, "holdout_names", lambda *args: ["a"])
    monkeypatch.setattr(driver, "proof_key", lambda *args: "k")
    monkeypatch.setattr(driver, "render_folder", lambda *args, **kwargs: None)
    monkeypatch.setattr(driver, "candidate_config", lambda *args: "cfg")
    monkeypatch.setattr(driver, "confirm_trips", pytest.fail)
    ctx = SimpleNamespace(candidate=tmp_path, log=lambda text: None, split=None, step_failures=[])
    args = SimpleNamespace(holdout_root=str(tmp_path), only=None, max_clips=0)
    holdout.step_holdout(ctx, tmp_path, [], args)
    assert not (tmp_path / "heldout_summary.json").exists()
