"""The random installation id: created once, shared by parallel runs, never derived and never made when it cannot be told."""

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from unittest.mock import Mock

import pytest

from modules import installation_id as ids

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def home(monkeypatch, tmp_path):
    monkeypatch.setattr(ids.Path, "home", lambda: tmp_path)
    monkeypatch.delenv(ids.batch_parent.PARENT_ENV, raising=False)
    # Set, then removed: monkeypatch then also undoes what the code under test writes there.
    monkeypatch.setenv(ids.RUN_ENV, "")
    monkeypatch.delenv(ids.RUN_ENV)
    return tmp_path


def _store(content):
    ids.path().parent.mkdir(exist_ok=True)
    ids.path().write_text(content, encoding="utf-8")


def test_first_use_announces_once_and_persists(monkeypatch):
    monkeypatch.setattr(ids.version, "__version__", "1.5.2")
    announce = Mock(side_effect=lambda: ids.path().exists() and pytest.fail("stored before the notice"))
    first = ids.identity(announce)
    monkeypatch.setattr(ids.version, "__version__", "1.6.0")
    assert ids.identity(announce) == first
    announce.assert_called_once()
    assert first == {"installation_id": first["installation_id"], "persistent": True, "first_seen_version": "1.5.2"}
    _check_random(first["installation_id"])


def _check_random(value):
    assert uuid.UUID(value).version == 4
    assert set(json.loads(ids.path().read_text(encoding="utf-8"))) == {"installation_id", "first_seen_version"}


def test_deleting_the_file_resets_the_id():
    first = ids.identity(Mock())
    ids.path().unlink()
    assert ids.identity(Mock())["installation_id"] != first["installation_id"]


@pytest.mark.parametrize("content", ["", "{", "[]", '{"installation_id": "John"}', '{"installation_id": 7}'])
def test_a_damaged_file_is_replaced(content):
    _store(content)
    replaced = ids.identity(Mock())
    assert ids.identity(Mock()) == replaced
    assert "John" not in ids.path().read_text(encoding="utf-8")


def test_an_edited_version_is_never_sent():
    _store(json.dumps({"installation_id": str(uuid.uuid4()), "first_seen_version": "C:/Users/John"}))
    assert ids.identity(Mock())["first_seen_version"] == "unknown"


def test_unwritable_folder_uses_one_id_for_the_run_and_its_children(home, monkeypatch):
    (home / ".ai-restore").write_text("a file where the folder should be", encoding="utf-8")
    announce = Mock()
    parent = ids.identity(announce)
    announce.assert_called_once()
    assert parent["persistent"] is False
    assert "first_seen_version" not in parent
    monkeypatch.setenv(ids.batch_parent.PARENT_ENV, "parent")
    assert ids.identity(announce) == parent
    announce.assert_called_once()


def test_an_unreadable_file_is_kept_not_replaced(monkeypatch):
    first = ids.identity(Mock())
    with monkeypatch.context() as locked:
        locked.setattr(ids.Path, "read_text", Mock(side_effect=PermissionError()))
        assert ids.identity(Mock())["persistent"] is False
    assert ids.identity(Mock()) == first
    assert ids.RUN_ENV not in os.environ


def test_a_failed_write_after_the_notice_does_not_repeat_it(monkeypatch):
    monkeypatch.setattr(ids, "_store", Mock(side_effect=OSError("disk full")))
    announce = Mock()
    assert ids.identity(announce)["persistent"] is False
    announce.assert_called_once()


def test_a_batch_child_reads_the_id_and_never_creates_one(monkeypatch):
    announce = Mock()
    monkeypatch.setenv(ids.batch_parent.PARENT_ENV, "parent")
    assert ids.identity(announce) is None
    assert not ids.path().parent.exists()
    monkeypatch.setenv(ids.RUN_ENV, "C:/Users/John")
    assert ids.identity(announce) is None
    monkeypatch.delenv(ids.batch_parent.PARENT_ENV)
    stored = ids.identity(Mock())
    monkeypatch.setenv(ids.batch_parent.PARENT_ENV, "parent")
    assert ids.identity(announce) == stored
    announce.assert_not_called()


def test_runs_started_together_agree_on_one_id(home):
    code = "from modules import installation_id as i; print('ID', i.identity(lambda: print('NOTICE', flush=True))['installation_id'])"
    lines = _together(code, home)
    found = [line for line in lines if line.startswith("ID ")]
    assert (len(found), len(set(found))) == (5, 1)
    assert lines.count("NOTICE") == 1


def _together(code, home):
    """The output lines of five interpreters started at once in one user folder."""
    env = {**os.environ, "USERPROFILE": str(home), "HOME": str(home), "PYTHONPATH": str(REPO)}
    runs = [subprocess.Popen([sys.executable, "-c", code], env=env, cwd=str(home), stdout=subprocess.PIPE, text=True) for _ in range(5)]
    return "".join(run.communicate(timeout=120)[0] for run in runs).splitlines()


def test_a_damaged_record_is_no_known_id(monkeypatch, tmp_path):
    monkeypatch.setattr(ids, "path", lambda: tmp_path / "installation.json")
    assert ids.known() is False
    (tmp_path / "installation.json").write_text("{}", encoding="utf-8")
    assert ids.known() is False
