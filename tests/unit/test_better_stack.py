"""Offline checks for what the two Better Stack channels send."""

import json
import queue
import subprocess
import threading
import time
from unittest.mock import Mock

import pytest

from modules import better_stack as bs
from tests.unit.better_stack_helpers import INSTALLATION, SETTINGS, capture_requests, keep_offline


@pytest.fixture(autouse=True)
def away_from_the_real_service(monkeypatch, tmp_path):
    keep_offline(monkeypatch, tmp_path)


@pytest.fixture
def sent(monkeypatch):
    return capture_requests(monkeypatch)


def test_privacy_and_correlation(sent):
    with bs.session("secret/path.wav", True):
        bs.event("run_started")
        bs.event("secret")
        bs.event("file_restored", total="secret")
        bs.failure("secret", ValueError())
        bs.failure("restore", MemoryError("secret"))
        bs.event("batch_finished", total=2, failed=1, elapsed=4.567)
    assert json.loads(sent[3][-1])["elapsed_s"] == 4.57
    _check_sent(sent)


def _check_sent(sent):
    assert len(sent) == 4
    assert all(b"secret" not in row[-1] and b"fake" not in row[-1] for row in sent)
    log = json.loads(sent[1][-1])
    assert log["mode"] == "unknown"
    _check_error(sent, log)


def _check_error(sent, log):
    assert log["error_type"] == "MemoryError"
    header, item, data = map(json.loads, sent[2][-1].splitlines())
    assert item == {"type": "event"}
    assert header["event_id"] == data["event_id"] == log["event_id"]
    assert log["run_id"] == data["tags"]["run_id"]
    _check_identity(log, data)


def _check_identity(log, data):
    assert log["installation_id"] == data["user"]["id"] == INSTALLATION["installation_id"]
    assert log["bug_id"] == data["tags"]["bug_id"]
    assert all(isinstance(value, str) for value in data["tags"].values())


def test_child_does_not_duplicate_batch(sent, monkeypatch):
    monkeypatch.setenv(bs.batch_parent.PARENT_ENV, "parent")
    with bs.session("auto", False):
        bs.event("batch_finished")
        bs.event("run_started")
        bs.event("file_restored")
    assert [json.loads(row[-1])["message"] for row in sent] == ["file_restored"]


@pytest.mark.parametrize("channel,host", [("LOG_TOKEN", bs.ERROR_HOST), ("ERROR_KEY", bs.LOG_HOST)])
def test_independent_channels_and_original_exception(sent, monkeypatch, channel, host):
    monkeypatch.setenv("AI_RESTORE_BETTERSTACK_" + channel, "")
    with pytest.raises(KeyError, match="private"), bs.session("auto", True):
        raise KeyError("private")
    assert len(sent) == 1
    assert sent[0][0] == host
    assert b"private" not in sent[0][-1]


def test_transport_closes(monkeypatch):
    conn = Mock()
    conn.getresponse.return_value.status = 202
    monkeypatch.setattr(bs, "HTTPSConnection", lambda host, timeout: conn)
    assert bs._send(bs.LOG_HOST, "/", {}, b"{}") == 202
    conn.close.assert_called_once()


@pytest.mark.parametrize("response", [OSError(), 429])
def test_bad_destination_does_not_block_other_channel(sent, monkeypatch, response):
    sender = Mock(side_effect=[response, 200])
    monkeypatch.setattr(bs, "_send", sender)
    with bs.session("auto", False):
        bs.event("run_started")
        bs.failure("restore", ValueError())
    assert [call.args[0] for call in sender.call_args_list] == [bs.LOG_HOST, bs.ERROR_HOST]
    assert not sent


def test_no_credentials_or_worker_unavailable(sent, monkeypatch):
    monkeypatch.setattr(bs.threading.Thread, "start", Mock(side_effect=RuntimeError()))
    with bs.session("auto", True):
        bs.event("run_started")
    broken = {"enabled": True, "BETTERSTACK_LOG_TOKEN": "a\nb", "BETTERSTACK_ERROR_KEY": ""}
    for settings in ({}, {**SETTINGS, "enabled": False}, broken):
        monkeypatch.setattr(bs, "_settings", Mock(return_value=settings))
        with bs.session("auto", False):
            bs.failure("restore", ValueError())
    assert not sent


def test_queue_reserves_shutdown_slot():
    pending = queue.Queue(maxsize=2)
    bs._put(pending, "first")
    bs._put(pending, "overflow")
    pending.put_nowait(None)
    assert pending.get_nowait() == "first"
    assert pending.get_nowait() is None


def test_reporting_under_memory_pressure_preserves_outcome(sent, monkeypatch):
    monkeypatch.setattr(bs, "_log", Mock(side_effect=MemoryError()))
    error = ValueError("original failure")
    with pytest.raises(ValueError) as caught, bs.session("auto", True):
        bs.event("file_restored")
        raise error
    assert caught.value is error
    assert not sent


def test_application_frames_exclude_private_exception_text(sent, monkeypatch):
    import restore_audio_hybrid as cli

    monkeypatch.setattr(cli, "check_dependencies", Mock(side_effect=MemoryError("private")))
    with bs.session("auto", True):
        assert cli._dependency_failure() == cli.EXIT_TASKS_FAILED
    record = json.loads(sent[1][-1].splitlines()[2])
    frames = record["exception"]["values"][0]["stacktrace"]["frames"]
    assert frames[0]["function"] == "_dependency_failure"
    assert b"private" not in sent[1][-1]


@pytest.mark.parametrize(
    ("platform", "code", "kind"),
    [
        ("win32", 0xC0000005, "AccessViolation"),
        ("win32", -1073741819, "AccessViolation"),
        ("win32", 0xC0000409, "FailFast"),
        ("linux", -11, "SegmentationFault"),
    ],
)
def test_parent_reports_native_fault_without_fake_trace(sent, monkeypatch, platform, code, kind):
    monkeypatch.setattr(bs.sys, "platform", platform)
    with bs.session("auto", True):
        for normal in (0, 1, -2, -9, -15, 0xC0000142, 0xC000013A):
            bs.child_exit(normal)
        bs.child_exit(code)
    log, envelope = sent
    assert json.loads(log[-1])["error_type"] == kind
    error = json.loads(envelope[-1].splitlines()[-1])
    assert error["exception"]["values"] == [{"type": kind, "value": "batch"}]
    assert error["event_id"] == json.loads(log[-1])["event_id"]


def test_native_fault_without_consent_never_reaches_transport(sent, monkeypatch):
    monkeypatch.setattr(bs, "_settings", lambda: {})
    with bs.session("auto", True):
        bs.child_exit(-11)
        bs.child_exit(0xC0000005)
    assert not sent


def test_two_pass_outcome_is_catalogued_numbers_only(sent):
    counts = dict.fromkeys(bs.TWO_PASS_COUNTS, 2)
    bs.two_pass_outcome(**counts)
    with bs.session("auto", True):
        bs.two_pass_outcome(**counts)
        bs.two_pass_outcome(**{**counts, "fallbacks": "private"})
        bs.two_pass_outcome(**counts, private=1)
    assert len(sent) == 1
    row = json.loads(sent[0][-1])
    assert row["message"] == "two_pass_finished"
    assert {name: row[name] for name in counts} == counts


def _join_all(workers):
    """A thread left running sends its queued events into the next test's list (macOS, 2026-12-31)."""
    for worker in workers:
        worker.join(timeout=10)
    assert not any(worker.is_alive() for worker in workers)


def test_a_hanging_service_never_holds_the_run(sent, monkeypatch):
    """200 events against a host that never answers: none waits, and the exit is bounded."""
    release = threading.Event()
    monkeypatch.setattr(bs, "_send", lambda *_item: release.wait(30) and 202)
    before = set(threading.enumerate())
    started = time.monotonic()
    with bs.session("auto", True):
        for _ in range(200):
            bs.event("run_started")
        assert time.monotonic() - started < 1.5
    assert time.monotonic() - started < 6
    release.set()
    _join_all(set(threading.enumerate()) - before)


@pytest.mark.parametrize(
    ("error", "number"),
    [
        (OSError(28, "No space left on device: secret"), 28),
        (subprocess.CalledProcessError(228, ["ffmpeg", "secret"]), 228),
        (subprocess.CalledProcessError("secret", ["ffmpeg"]), 0),
        (ValueError("secret"), 0),
    ],
)
def test_an_error_carries_its_number_and_nothing_else_of_it(sent, error, number):
    with bs.session("auto", True):
        bs.failure("restore", error)
        bs.handled(*bs.described(error))
    assert [json.loads(row[-1])["error_number"] for row in sent[::2]] == [number, number]
    assert all(b"secret" not in row[-1] for row in sent)
