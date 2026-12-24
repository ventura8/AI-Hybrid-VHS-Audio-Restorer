"""Offline checks for what the two Better Stack channels send."""

import json
import queue
import subprocess
import sys
import threading
import time
import types
from unittest.mock import Mock

import pytest

from modules import better_stack as bs
from modules import utils

SETTINGS = {"enabled": True, "BETTERSTACK_LOG_TOKEN": "fakeLog", "BETTERSTACK_ERROR_KEY": "fakeError"}
INSTALLATION = {"installation_id": "0b8e9a52-6a0f-4a43-8d0c-0b8f7a3f5c11", "persistent": True, "first_seen_version": "1.5.2"}


@pytest.fixture(autouse=True)
def away_from_the_real_service(monkeypatch, tmp_path):
    """No test reads the real user folder, the shipped credentials or the network."""
    monkeypatch.setattr(bs.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(bs, "PUBLIC_INGESTION", {"BETTERSTACK_LOG_TOKEN": "shippedLog", "BETTERSTACK_ERROR_KEY": "shippedError"})
    monkeypatch.setattr(bs, "HTTPSConnection", Mock(side_effect=OSError("no network in tests")))


@pytest.fixture
def sent(monkeypatch):
    for name in SETTINGS:
        monkeypatch.delenv("AI_RESTORE_" + name, raising=False)
    monkeypatch.delenv(bs.batch_parent.PARENT_ENV, raising=False)
    monkeypatch.setattr(bs, "_settings", lambda: SETTINGS)
    monkeypatch.setattr(bs.installation_id, "identity", lambda announce: INSTALLATION)
    records = []

    def capture(*item):
        records.append(item)
        return 202

    monkeypatch.setattr(bs, "_send", capture)
    return records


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


def _errors(sent):
    return [json.loads(row[-1].splitlines()[2]) for row in sent if row[0] == bs.ERROR_HOST]


def test_a_bug_keeps_its_group_across_releases(sent, monkeypatch):
    for release, line in (("1.5.2", 3), ("1.5.3", 40)):
        monkeypatch.setattr(bs.version, "__version__", release)
        with bs.session("auto", True):
            bs._report("restore", "KeyError", [{"module": "modules.fake_stage", "function": "broken", "lineno": line, "in_app": True}])
    first, second = _errors(sent)
    assert first["fingerprint"] == second["fingerprint"] == ["restore", "KeyError", "modules.fake_stage.broken"]
    assert (first["release"], second["release"]) == ("1.5.2", "1.5.3")
    assert first["tags"]["bug_id"] == second["tags"]["bug_id"]


def _run_a_failing_command():
    utils.attempt_cpu_run_with_retry(lambda _threads: [sys.executable, "-c", "raise SystemExit(1)"], 1, total_duration=1)


def _failing_step(name):
    """The function above as the application step `modules.<name>.<name>`."""
    code = _run_a_failing_command.__code__.replace(co_name=name)
    return types.FunctionType(code, {"__name__": f"modules.{name}", "utils": utils, "sys": sys})


def test_two_failing_commands_are_two_bugs(sent):
    """A command's error unwinds through the shared launchers; the step that ran it names the bug."""
    for name in ("declick_step", "mux_step"):
        with bs.session("auto", True):
            with pytest.raises(subprocess.CalledProcessError) as caught:
                _failing_step(name)()
            bs.failure("restore", caught.value)
    groups = [data["fingerprint"] for data in _errors(sent)]
    last = "modules.utils._finish_command"
    assert groups == [["restore", "CalledProcessError", f"modules.{name}.{name}", last] for name in ("declick_step", "mux_step")]


def test_a_bug_inside_the_plumbing_keeps_its_own_name():
    frames = [{"module": "modules.step", "function": "run"}, *({"module": "modules.utils", "function": name} for name in "abba")]
    assert bs._grouping("restore", "KeyError", frames) == ["restore", "KeyError", "modules.step.run", "modules.utils.b"]


def test_a_handled_step_is_a_warning_with_its_own_group(sent):
    bs.handled("ValueError", [])
    with bs.session("auto", True):
        bs.handled("ValueError", [{"module": "modules.gate", "function": "judge", "lineno": 3, "in_app": True}])
    (data,) = _errors(sent)
    assert (data["level"], data["fingerprint"]) == ("warning", ["two_pass", "ValueError", "modules.gate.judge"])
    log = json.loads(next(row[-1] for row in sent if row[0] == bs.LOG_HOST))
    assert (log["message"], log["level"], log["bug_id"]) == ("step_failed", "warning", data["tags"]["bug_id"])


def test_error_type_is_a_python_or_application_class():
    from modules.memory_guard import VanishedWorkFile

    library = type("UserNamedThing", (RuntimeError,), {"__module__": "somewhere.else"})
    assert bs._kind(library("private")) == "RuntimeError"
    assert bs._kind(VanishedWorkFile("private")) == "VanishedWorkFile"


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


def test_a_hanging_service_never_holds_the_run(sent, monkeypatch):
    """200 events against a host that never answers: none waits, and the exit is bounded."""
    release = threading.Event()
    monkeypatch.setattr(bs, "_send", lambda *_item: release.wait(30) and 202)
    started = time.monotonic()
    with bs.session("auto", True):
        for _ in range(200):
            bs.event("run_started")
        assert time.monotonic() - started < 1.5
    assert time.monotonic() - started < 6
    release.set()
