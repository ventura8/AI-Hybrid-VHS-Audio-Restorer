"""A process Windows could not start for want of commit (0xC0000142): waited for, retried, never a skipped stage."""

import subprocess
from types import SimpleNamespace

import pytest

from modules import batch_free_memory as bfm
from modules import batch_parent, memory_guard, process_start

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
    assert (
        bool(process_start.is_start_failure_code(UNSIGNED)),
        bool(process_start.is_start_failure_code(SIGNED)),
        bool(process_start.is_start_failure_code(1)),
    ) == (True, True, False)
    assert not process_start.is_start_failure_code(None)
    assert process_start.is_transient_exit(process_start.EXIT_RESOURCE)
    assert not process_start.is_transient_exit(0)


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
    assert (process_start.retrying(start, "ffmpeg", log=logs.append, sleep=sleeps.append), len(calls), sum(sleeps)) == (
        0,
        3,
        process_start.BACKOFF_S * 2,
    )
    assert len(logs) == 2
    assert max(sleeps) <= process_start.STEP_S
    assert not process_start.seen()


def test_retries_are_bounded_and_only_a_failed_file_is_noted():
    start, calls = _codes(*[UNSIGNED] * 10)
    assert process_start.retrying(start, "ffmpeg", log=lambda text: None, sleep=lambda s: None) == UNSIGNED
    assert len(calls) == process_start.RETRIES + 1
    assert not process_start.seen()
    assert not process_start._file


def test_an_ordinary_failure_is_not_retried():
    start, calls = _codes(1)
    assert process_start.retrying(start, "ffmpeg", sleep=lambda s: None) == 1
    assert len(calls) == 1
    assert not process_start.seen()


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
    assert sum(sleeps) == process_start.POLL_S * 2
    assert max(sleeps) <= process_start.STEP_S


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
    assert process_start._file
    assert not process_start.seen()
    process_start.end_file(False)
    assert process_start.seen()
    assert not process_start._file
    memory_guard.reraise_unrecoverable(subprocess.CalledProcessError(1, ["ffmpeg"]))


def _render_ctx(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for name in ("a", "b"):
        (src / f"{name}.mkv").write_bytes(b"x")
    return SimpleNamespace(python="python", night=tmp_path, render_failures=[], log=lambda text: None)
