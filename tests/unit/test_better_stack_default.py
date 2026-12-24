"""Diagnostics are on by default and off when the user says so; one run end to end against a local fake server."""

import json
import sys
import threading
import time
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import Mock

import pytest

from modules import better_stack as bs

SETTINGS = {"enabled": True, "BETTERSTACK_LOG_TOKEN": "fakeLog", "BETTERSTACK_ERROR_KEY": "fakeError"}


@pytest.fixture(autouse=True)
def away_from_the_real_service(monkeypatch, tmp_path):
    """No test reads the real user folder, the shipped credentials or the network."""
    monkeypatch.setattr(bs.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(bs, "INGESTION", {"BETTERSTACK_LOG_TOKEN": "shippedLog", "BETTERSTACK_ERROR_KEY": "shippedError"})
    monkeypatch.setattr(bs, "HTTPSConnection", Mock(side_effect=OSError("no network in tests")))


@pytest.fixture
def user_run(monkeypatch):
    """A run outside CI and pytest, as a user starts it."""
    monkeypatch.setattr(bs, "_automated", lambda: False)
    monkeypatch.delenv("AI_RESTORE_DIAGNOSTICS", raising=False)


def _write_settings(folder, content):
    data = folder / ".ai-restore" / "betterstack.json"
    data.parent.mkdir(exist_ok=True)
    data.write_text(content, encoding="utf-8")


def test_reporting_is_on_by_default(user_run):
    assert bs._settings() == {"enabled": True}
    assert bs._token({"enabled": True}, "BETTERSTACK_LOG_TOKEN") == "shippedLog"


def test_ci_pytest_and_test_children_send_nothing(monkeypatch):
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    assert bs._settings() == {}
    monkeypatch.delitem(sys.modules, "pytest")
    assert not bs._automated()
    for name in ("CI", "PYTEST_CURRENT_TEST"):
        with monkeypatch.context() as run:
            run.setenv(name, "1")
            assert bs._settings() == {}


@pytest.mark.parametrize("value", ["0", "false", "OFF", " no ", "disabled"])
def test_environment_opt_out_wins_over_the_file(user_run, monkeypatch, tmp_path, value):
    _write_settings(tmp_path, json.dumps(SETTINGS))
    monkeypatch.setenv("AI_RESTORE_DIAGNOSTICS", value)
    assert bs._settings() == {}


@pytest.mark.parametrize("content", ['{"enabled": false}', '{"enabled": "no"}', '{"enabled": null}', '{"Enabled": false}', "[1]", "{", ""])
def test_file_opt_out_wins_over_the_environment(user_run, monkeypatch, tmp_path, content):
    """A damaged file counts as opted out: no request, no id, no notice."""
    _write_settings(tmp_path, content)
    monkeypatch.setenv("AI_RESTORE_DIAGNOSTICS", "1")
    monkeypatch.setenv("AI_RESTORE_BETTERSTACK_LOG_TOKEN", "fakeLog")
    identity = Mock()
    monkeypatch.setattr(bs.installation_id, "identity", identity)
    with bs.session("auto", True):
        bs.event("run_started")
    identity.assert_not_called()
    assert not (tmp_path / ".ai-restore" / "installation.json").exists()


def test_unreadable_file_counts_as_opted_out(user_run, tmp_path):
    (tmp_path / ".ai-restore" / "betterstack.json").mkdir(parents=True)
    assert bs._settings() == {}


def test_settings_file_overrides_the_shipped_credentials(user_run, monkeypatch, tmp_path):
    _write_settings(tmp_path, "\ufeff" + json.dumps({"BETTERSTACK_LOG_TOKEN": "own", "BETTERSTACK_ERROR_KEY": ""}))
    settings = bs._settings()
    assert settings["enabled"] is True
    assert bs._token(settings, "BETTERSTACK_LOG_TOKEN") == "own"
    assert bs._token(settings, "BETTERSTACK_ERROR_KEY") == ""
    monkeypatch.setenv("AI_RESTORE_BETTERSTACK_LOG_TOKEN", "fromEnv")
    assert bs._token(settings, "BETTERSTACK_LOG_TOKEN") == "fromEnv"


def test_a_source_checkout_without_keys_is_silent(user_run, monkeypatch, tmp_path, capsys):
    """Blank keys, as in the repository: nothing is sent, no notice is printed and no id is created."""
    for name in ("BETTERSTACK_LOG_TOKEN", "BETTERSTACK_ERROR_KEY"):
        monkeypatch.delenv("AI_RESTORE_" + name, raising=False)
    monkeypatch.setattr(bs, "INGESTION", {"BETTERSTACK_LOG_TOKEN": "", "BETTERSTACK_ERROR_KEY": ""})
    connection = Mock()
    monkeypatch.setattr(bs, "HTTPSConnection", connection)
    with bs.session("auto", True):
        bs.event("run_started")
    connection.assert_not_called()
    assert capsys.readouterr().out == ""
    assert not (tmp_path / ".ai-restore").exists()


@pytest.fixture
def server(monkeypatch):
    """A local stand-in for both destinations; yields the requests it received."""
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.append((self.path, dict(self.headers), body))
            self.send_response(202)
            self.end_headers()

        def log_message(self, *_args):
            return

    local = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=local.serve_forever, daemon=True).start()
    monkeypatch.setattr(bs, "HTTPSConnection", lambda host, timeout: HTTPConnection("127.0.0.1", local.server_port, timeout=timeout))
    yield received
    local.shutdown()
    local.server_close()


def test_first_run_end_to_end(user_run, server, capsys):
    """The notice comes first and once; both channels carry the same stored id."""
    for _ in range(2):
        with bs.session("auto", True):
            bs.event("run_started")
            bs.failure("restore", ValueError("private"))
    assert capsys.readouterr().out.count("[Diagnostics]") == 1
    assert len(_ids(server)) == 1
    _check_requests(server)


def _check_requests(received):
    paths, headers, bodies = zip(*received)
    assert paths == ("/", "/", bs.ERROR_PATH) * 2
    assert headers[0]["Authorization"] == "Bearer shippedLog"
    assert b"private" not in b"".join(bodies)


def _ids(received):
    """Every installation id in the received logs and errors."""
    return {_id_of(path, body) for path, _, body in received}


def _id_of(path, body):
    if path == "/":
        return json.loads(body)["installation_id"]
    return json.loads(body.splitlines()[2])["user"]["id"]


def test_nothing_is_sent_when_the_notice_cannot_be_shown(user_run, server, monkeypatch):
    monkeypatch.setattr(bs, "_announce", Mock(side_effect=ValueError("closed console")))
    with bs.session("auto", True):
        bs.event("run_started")
    assert not server


def test_unreachable_service_costs_the_run_nothing(user_run, monkeypatch):
    """The first refused connection ends the attempts, and the sender leaves at once."""
    refused = Mock(side_effect=OSError("no network"))
    monkeypatch.setattr(bs, "HTTPSConnection", refused)
    started = time.monotonic()
    with bs.session("auto", True):
        for _ in range(200):
            bs.event("run_started")
    assert time.monotonic() - started < 1.5
    refused.assert_called_once()
