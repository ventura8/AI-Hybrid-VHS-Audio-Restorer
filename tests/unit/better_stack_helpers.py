"""Shared by the Better Stack tests: fake settings, no network, and the requests a session would send."""

from unittest.mock import Mock

from modules import better_stack as bs

SETTINGS = {"enabled": True, "BETTERSTACK_LOG_TOKEN": "fakeLog", "BETTERSTACK_ERROR_KEY": "fakeError"}
INSTALLATION = {"installation_id": "0b8e9a52-6a0f-4a43-8d0c-0b8f7a3f5c11", "persistent": True, "first_seen_version": "1.5.2"}


def keep_offline(monkeypatch, tmp_path):
    """No test reads the real user folder, the shipped credentials or the network."""
    monkeypatch.setattr(bs.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(bs, "INGESTION", {"BETTERSTACK_LOG_TOKEN": "shippedLog", "BETTERSTACK_ERROR_KEY": "shippedError"})
    monkeypatch.setattr(bs, "HTTPSConnection", Mock(side_effect=OSError("no network in tests")))


def capture_requests(monkeypatch):
    """Turn reporting on with fake settings; returns the list every request is recorded in instead of being sent."""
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
