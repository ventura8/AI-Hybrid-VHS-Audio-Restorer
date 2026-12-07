"""A run that is stopping starts no command, and every command it did start is registered for the cleanup."""

import threading
from unittest.mock import MagicMock, patch

import pytest

from modules import process_owner, utils


@pytest.fixture(name="registry")
def _registry(monkeypatch):
    monkeypatch.setattr(process_owner, "REFUSING", False)
    monkeypatch.setattr(utils, "_active_processes", set())
    monkeypatch.setattr(utils, "_launch_lock", threading.Lock())
    return utils._active_processes


def test_a_command_started_before_the_stop_is_registered(registry):
    process = MagicMock()
    with patch("modules.utils.subprocess.Popen", return_value=process):
        assert utils._start_process(["ffmpeg"]) is process
    assert process in registry


def test_no_command_starts_once_the_run_is_stopping(registry):
    utils.refuse_new_processes()
    with patch("modules.utils.subprocess.Popen") as popen, pytest.raises(utils.RunStoppingError):
        utils._start_process(["cathar"])
    popen.assert_not_called()
    assert not registry


def _launch_held_open(started, release, process):
    """A Popen that signals once it runs and returns only when released: the gap before registration."""

    def slow_popen(*_args, **_kwargs):
        started.set()
        release.wait(5)
        return process

    return slow_popen


def test_the_stop_waits_for_a_launch_between_its_start_and_registration(registry):
    started, release, process = threading.Event(), threading.Event(), MagicMock()
    with patch("modules.utils.subprocess.Popen", side_effect=_launch_held_open(started, release, process)):
        launcher = threading.Thread(target=utils._start_process, args=(["ffmpeg"],))
        launcher.start()
        started.wait(5)
        stopper = threading.Thread(target=utils.refuse_new_processes)
        stopper.start()
        stopper.join(0.2)
        waited = stopper.is_alive()
        release.set()
        launcher.join(5)
        stopper.join(5)
    assert waited
    assert process in registry


def test_the_cleanup_stops_its_processes_when_logging_fails(registry):
    process = MagicMock()
    process.poll.return_value = None
    registry.add(process)
    with patch("modules.utils.log_msg", side_effect=OSError("disk full")), patch("modules.utils.time.sleep"):
        utils.cleanup_subprocesses()
    process.terminate.assert_called_once()
    process.kill.assert_called_once()
    assert not utils._active_processes


@pytest.mark.usefixtures("registry")
def test_a_command_is_tagged_with_its_owner_and_a_stopped_owner_starts_none(monkeypatch):
    monkeypatch.setattr(process_owner, "STOPPED", set())
    process = MagicMock()
    with patch("modules.utils.subprocess.Popen", return_value=process):
        utils._start_process(["ffmpeg"])
        assert process.started_by == threading.get_ident()
        with process_owner.owned_by("render"):
            utils._start_process(["cathar"])
            assert process.started_by == "render"
            process_owner.stop("render")
            with pytest.raises(utils.RunStoppingError):
                utils._start_process(["cathar"])
        utils._start_process(["ffmpeg"])
        process_owner.release("render")
        with process_owner.owned_by("render"):
            utils._start_process(["cathar"])
    assert process_owner.current() == threading.get_ident()
