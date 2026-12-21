"""Offline checks for the two opt-in Better Stack channels."""

import json
import queue
import sys
from unittest.mock import Mock

import pytest

from modules import better_stack as bs

SETTINGS = {"enabled": True, "BETTERSTACK_LOG_TOKEN": "fakeLog", "BETTERSTACK_ERROR_KEY": "fakeError"}


@pytest.fixture
def sent(monkeypatch):
    for name in SETTINGS:
        monkeypatch.delenv("AI_RESTORE_" + name, raising=False)
    monkeypatch.delenv(bs.batch_parent.PARENT_ENV, raising=False)
    monkeypatch.setattr(bs, "_settings", lambda: SETTINGS)
    records = []

    def capture(*item):
        records.append(item)
        return 202

    monkeypatch.setattr(bs, "_send", capture)
    return records


def test_reporting_is_opt_in(monkeypatch, tmp_path):
    monkeypatch.setattr(bs.Path, "home", lambda: tmp_path)
    monkeypatch.setenv("AI_RESTORE_DIAGNOSTICS", "1")
    assert bs._settings() == {}
    monkeypatch.delitem(sys.modules, "pytest")
    monkeypatch.setenv("CI", "1")
    assert bs._settings() == {}
    monkeypatch.delenv("CI")
    monkeypatch.delenv("AI_RESTORE_DIAGNOSTICS")
    assert bs._settings() == {}


def test_settings_file(monkeypatch, tmp_path):
    monkeypatch.setattr(bs.Path, "home", lambda: tmp_path)
    monkeypatch.delitem(sys.modules, "pytest")
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setenv("AI_RESTORE_DIAGNOSTICS", "1")
    assert bs._settings() == {"enabled": True}
    data = tmp_path / ".ai-restore" / "betterstack.json"
    data.parent.mkdir()
    for content in ("[1]", "{"):
        data.write_text(content, encoding="utf-8")
        assert bs._settings() == {}
    data.write_text(json.dumps(SETTINGS), encoding="utf-8")
    assert bs._settings() == SETTINGS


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
    for settings in ({}, {"enabled": True}, {"enabled": True, "BETTERSTACK_LOG_TOKEN": "a\nb"}):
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
