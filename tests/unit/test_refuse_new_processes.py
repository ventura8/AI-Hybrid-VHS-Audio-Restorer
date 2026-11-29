"""A run that is stopping kills every command it starts from then on."""

from unittest.mock import MagicMock

from modules import utils


def test_a_command_started_while_stopping_is_killed(monkeypatch):
    monkeypatch.setattr(utils, "_refusing_processes", False)
    monkeypatch.setattr(utils, "_active_processes", set())
    before = MagicMock()
    utils._register_process(before)
    before.kill.assert_not_called()
    utils.refuse_new_processes()
    after = MagicMock()
    utils._register_process(after)
    after.kill.assert_called_once()
    assert {before, after} <= utils._active_processes
