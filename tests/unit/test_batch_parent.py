"""A batch child stops when the batch that started it is gone."""

import os
import subprocess
import sys
import threading
from unittest.mock import patch

import psutil

from modules import batch_parent


def test_token_names_this_process_and_reads_alive():
    token = batch_parent.token()
    assert token.startswith(f"{os.getpid()}:")
    assert batch_parent.alive(token)


def test_a_reused_pid_does_not_pass_for_the_parent():
    assert not batch_parent.alive(f"{os.getpid()}:1.0")


def test_an_exited_parent_reads_gone():
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    token = f"{child.pid}:{psutil.Process(child.pid).create_time()!r}"
    child.wait()
    assert not batch_parent.alive(token)


def test_an_unreadable_token_reads_alive():
    assert batch_parent.alive("not-a-token")
    with patch("psutil.Process", side_effect=psutil.AccessDenied()):
        assert batch_parent.alive("12:3.0")


def test_no_watchdog_outside_a_batch():
    assert batch_parent.start_watchdog(env={}) is None


def test_the_watchdog_stops_the_child_once_the_parent_is_gone():
    stopped = threading.Event()
    with patch.object(batch_parent, "alive", side_effect=[True, False]):
        event = batch_parent.start_watchdog(env={batch_parent.PARENT_ENV: "1:2.0"}, stop=stopped.set, interval=0.01)
        assert stopped.wait(2)
    event.set()


def test_the_watchdog_leaves_a_live_parent_alone():
    stopped = threading.Event()
    with patch.object(batch_parent, "alive", return_value=True):
        event = batch_parent.start_watchdog(env={batch_parent.PARENT_ENV: "1:2.0"}, stop=stopped.set, interval=0.01)
        assert not stopped.wait(0.1)
        event.set()


def test_stop_cleans_up_and_exits_with_the_parent_gone_code():
    with (
        patch("modules.utils.cleanup_subprocesses") as cleanup,
        patch("modules.utils.refuse_new_processes"),
        patch.object(batch_parent.os, "_exit") as exit_,
    ):
        batch_parent._stop()
    cleanup.assert_called_once()
    exit_.assert_called_once_with(batch_parent.EXIT_PARENT_GONE)


class _FakeProcess:
    def __init__(self, status="running", created=100.0):
        self._status, self._created = status, created

    def status(self):
        return self._status

    def create_time(self):
        return self._created


def test_a_zombie_parent_reads_gone():
    with patch("psutil.Process", return_value=_FakeProcess(status=psutil.STATUS_ZOMBIE)):
        assert not batch_parent.alive("12:100.0")


def test_a_start_time_drift_within_the_tolerance_reads_alive():
    with patch("psutil.Process", return_value=_FakeProcess(created=101.5)):
        assert batch_parent.alive("12:100.0")
    with patch("psutil.Process", return_value=_FakeProcess(created=103.0)):
        assert not batch_parent.alive("12:100.0")


def test_stop_exits_even_when_logging_and_cleanup_fail():
    with (
        patch("modules.utils.log_msg", side_effect=OSError("disk full")),
        patch("modules.utils.cleanup_subprocesses", side_effect=RuntimeError("stuck")),
        patch("modules.utils.refuse_new_processes") as refuse,
        patch.object(batch_parent.os, "_exit") as exit_,
    ):
        batch_parent._stop()
    refuse.assert_called_once()
    exit_.assert_called_once_with(batch_parent.EXIT_PARENT_GONE)
