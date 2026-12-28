"""The review of the 0xC0000142 retry (2026-12-03): no thread halving on a start failure, the start failure counted per
failed file, stale derived files removed, interruptible waits, WinError 1455, the cause only, a warned timeout."""

import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

import restore_audio_hybrid as app
from modules import batch_parent, process_owner, process_start, utils
from scripts import confirm_presets_holdout as holdout
from scripts import confirm_presets_plumbing as plumbing
from scripts import confirm_two_pass_presets as driver

UNSIGNED, SIGNED = 3221225794, -1073741502


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(process_start, "_seen", [])
    monkeypatch.setattr(process_start, "_file", [])
    monkeypatch.setattr(process_start, "free_commit_gb", lambda: 100.0)
    monkeypatch.delenv(batch_parent.PARENT_ENV, raising=False)


def _codes(*codes):
    queue, calls = list(codes), []

    def start():
        calls.append(1)
        return queue.pop(0)

    return start, calls


def _builder(seen):
    def build(value):
        seen.append(value)
        return ["ffmpeg", "-threads", str(value)]

    return build


def _raise_start_failure(*args, **kwargs):
    raise subprocess.CalledProcessError(UNSIGNED, ["ffmpeg"])


def test_a_cpu_run_raises_a_start_failure_at_once(monkeypatch):
    threads = []
    monkeypatch.setattr(utils, "run_command_with_progress", _raise_start_failure)
    monkeypatch.setattr(utils, "log_msg", lambda *args, **kwargs: None)
    builder = _builder(threads)
    with pytest.raises(subprocess.CalledProcessError):
        utils.attempt_cpu_run_with_retry(builder, 8, total_duration=1.0)
    assert threads == [8]
    assert not utils._retry_with_fewer_threads(subprocess.CalledProcessError(SIGNED, ["ffmpeg"]), 8)


def test_a_gpu_run_raises_a_start_failure_at_once(monkeypatch):
    sizes = []
    monkeypatch.setattr(utils, "run_command_with_progress", _raise_start_failure)
    builder = _builder(sizes)
    with pytest.raises(subprocess.CalledProcessError):
        utils.attempt_run_with_retry(builder, 8)
    assert sizes == [8]


def test_the_start_failure_is_reset_per_file():
    process_start.note()
    process_start.begin_file()
    process_start.end_file(False)
    assert not process_start.seen()
    process_start.note()
    process_start.end_file(True)
    assert not process_start.seen()
    assert not process_start._file


def test_a_tracked_file_counts_only_its_own_start_failure(monkeypatch):
    results = iter([("noted", False), ("clean", False), ("noted", True)])

    def restore(path, gpu_name, target_output_dir):
        kind, ok = next(results)
        if kind == "noted":
            process_start.note()
        return ok

    monkeypatch.setattr(app, "process_hybrid_audio", restore)
    monkeypatch.setattr(app.separator_cache, "release", lambda: None)
    monkeypatch.setattr(app.run_status, "begin_file", lambda index: None)
    monkeypatch.setattr(app.run_status, "end_file", lambda: None)
    assert not app._restore_tracked(0, Path("a.mp4"), "cpu")
    assert process_start.seen()
    monkeypatch.setattr(process_start, "_seen", [])
    assert (
        bool(app._restore_tracked(1, Path("b.mp4"), "cpu")),
        bool(process_start.seen()),
        bool(app._restore_tracked(2, Path("c.mp4"), "cpu")),
    ) == (False, False, True)
    assert not process_start.seen()


def _stop_by(monkeypatch, stop):
    if stop == "refusing":
        monkeypatch.setattr(process_owner, "REFUSING", True)
    elif stop == "owner":
        monkeypatch.setattr(process_owner, "STOPPED", {process_owner.current()})
    else:
        monkeypatch.setenv(batch_parent.PARENT_ENV, "1:x")
        monkeypatch.setattr(batch_parent, "alive", lambda parent: False)


@pytest.mark.parametrize("stop", ["refusing", "owner", "parent"])
def test_a_stopping_run_ends_the_waits(monkeypatch, stop):
    _stop_by(monkeypatch, stop)
    assert process_start.stopping()
    start, calls = _codes(UNSIGNED, 0)
    assert process_start.retrying(start, "ffmpeg", log=lambda text: None, sleep=pytest.fail) == UNSIGNED
    assert len(calls) == 1
    assert not process_start.wait_for_commit(10.0, sleep=pytest.fail, read=lambda: 1.0)


def test_a_live_parent_does_not_stop_the_waits(monkeypatch):
    monkeypatch.setenv(batch_parent.PARENT_ENV, "1:x")
    monkeypatch.setattr(batch_parent, "alive", lambda parent: True)
    assert not process_start.stopping()


def test_a_stop_during_the_backoff_ends_the_retries(monkeypatch):
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 3:
            monkeypatch.setattr(process_owner, "REFUSING", True)

    start, calls = _codes(UNSIGNED, 0)
    assert process_start.retrying(start, "ffmpeg", log=lambda text: None, sleep=sleep) == UNSIGNED
    assert len(calls) == 1
    assert len(sleeps) == 3


def test_a_stop_during_the_commit_wait_ends_the_retries(monkeypatch):
    monkeypatch.setattr(process_start, "nap", lambda seconds, sleep: True)
    monkeypatch.setattr(process_start, "wait_for_commit", lambda sleep: monkeypatch.setattr(process_owner, "REFUSING", True))
    start, calls = _codes(UNSIGNED, 0)
    assert process_start.retrying(start, "ffmpeg", log=lambda text: None) == UNSIGNED
    assert len(calls) == 1


def test_a_nap_that_ends_while_stopping_says_so(monkeypatch):
    monkeypatch.setattr(process_start, "stopping", iter([False, True]).__next__)
    assert not process_start.nap(0.5, lambda seconds: None)


def test_a_popen_short_of_commit_is_a_start_failure_and_retried():
    error = OSError(12, "The paging file is too small")
    error.winerror = process_start.COMMITMENT_LIMIT
    queue = [error, 0]

    def start():
        item = queue.pop(0)
        if isinstance(item, OSError):
            raise item
        return item

    assert process_start.is_start_failure(error)
    assert process_start.retrying(start, "ffmpeg", log=lambda text: None, sleep=lambda s: None) == 0
    assert not queue


def test_another_oserror_is_raised_at_once():
    def start():
        raise FileNotFoundError("ffmpeg")

    with pytest.raises(FileNotFoundError):
        process_start.retrying(start, "ffmpeg", sleep=pytest.fail)


def test_the_context_is_not_a_cause():
    try:
        try:
            raise subprocess.CalledProcessError(UNSIGNED, ["ffmpeg"])
        except subprocess.CalledProcessError:
            raise ValueError("cleanup failed while handling it")  # the context, never a cause
    except ValueError as outer:
        assert not process_start.is_start_failure(outer)


def test_a_commit_wait_that_times_out_warns(caplog):
    now = [0.0]

    def sleep(seconds):
        now[0] += seconds

    with caplog.at_level("WARNING", logger=process_start.__name__):
        assert not process_start.wait_for_commit(10.0, sleep=sleep, clock=lambda: now[0], read=lambda: 1.0)
    assert any(record.levelname == "WARNING" for record in caplog.records)


def _seed(paths):
    for path in paths:
        path.write_text("stale", encoding="utf-8")


def test_an_unscored_step_removes_its_stale_derived_files(tmp_path):
    trips = tmp_path / "ia_confirm_trips.txt"
    _seed([trips])
    assert not plumbing.write_summary(tmp_path / "ia_summary.json", 4, 0, stale=(trips,))
    assert not trips.exists()
    verdict, local_trips = tmp_path / "local_verdict.json", tmp_path / "local_confirm_trips.txt"
    _seed([verdict, local_trips])
    ctx = SimpleNamespace(log=lambda text: None, step_failures=[])
    assert ((driver.write_verdict(ctx, [], 3, verdict, stale=(local_trips,)) is None), ctx.step_failures, bool(verdict.exists())) == (
        True,
        ["local_verdict scored 0/3"],
        False,
    )
    assert not local_trips.exists()


def test_an_unscored_holdout_removes_its_stale_files(monkeypatch, tmp_path):
    monkeypatch.setattr(holdout, "holdout_names", lambda *args: ["a"])
    monkeypatch.setattr(driver, "proof_key", lambda *args: "k")
    monkeypatch.setattr(driver, "render_folder", lambda *args, **kwargs: None)
    monkeypatch.setattr(driver, "candidate_config", lambda *args: "cfg")
    monkeypatch.setattr(driver, "confirm_trips", pytest.fail)
    stale = [tmp_path / "heldout_summary.json", tmp_path / "heldout_confirm_trips.txt"]
    _seed(stale)
    ctx = SimpleNamespace(candidate=tmp_path, log=lambda text: None, split=None, step_failures=[])
    holdout.step_holdout(ctx, tmp_path, [], SimpleNamespace(holdout_root=str(tmp_path), only=None, max_clips=0))
    assert ctx.step_failures == ["heldout_verdict scored 0/1"]
    assert not any(path.exists() for path in stale)


def test_an_unscored_rv2_step_removes_its_stale_reference(monkeypatch, tmp_path):
    monkeypatch.setattr(driver, "rv2_kind", lambda ctx: "rv2")
    monkeypatch.setattr(driver, "prepare_set", lambda *args: (["fx"], [], {}))
    monkeypatch.setattr(driver, "rv2_targets", lambda ctx: {})
    monkeypatch.setattr(driver, "fixture_targets", lambda targets, multi: {})
    monkeypatch.setattr(driver, "rv2_summary", lambda scores, single: "")
    monkeypatch.setitem(sys.modules, "scripts.score_reference", types.SimpleNamespace(score_pair=None))
    monkeypatch.setattr(sys, "path", list(sys.path))
    reference = tmp_path / "rv2_reference.json"
    _seed([reference])
    ctx = SimpleNamespace(candidate=tmp_path, log=lambda text: None, step_failures=[])
    driver.step_rv2(ctx, tmp_path, "t", [], SimpleNamespace(max_clips=0, only=None))
    assert ctx.step_failures == ["rv2 scored 0/1"]
    assert not reference.exists()
    assert not (tmp_path / "rv2_summary.json").exists()
