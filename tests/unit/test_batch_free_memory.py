"""The batch launcher's free-memory start gate (`modules/batch_free_memory.py`)."""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

import restore_audio_hybrid
from modules import batch_free_memory as bfm
from modules import batch_jobs


class Clock:
    """A fake monotonic clock that `sleep` advances."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def _run(readings, others=True):
    clock, logs = Clock(), []
    with patch.object(bfm, "free_gb", side_effect=readings):
        waited = bfm.wait_for_memory("a.mp4", 10.0, lambda: others, logs.append, clock, clock.sleep)
    return waited, logs


def test_a_file_that_fits_starts_at_once():
    waited, logs = _run([(40.0, 40.0)])
    assert waited == 0.0
    assert not logs


def test_a_file_waits_then_starts_and_logs_once():
    waited, logs = _run([(5.0, 40.0), (40.0, 5.0), (40.0, 9.5), (40.0, 30.0)])
    assert waited == 3 * bfm.POLL_S
    assert len(logs) == 1
    assert "waiting for 10.0 GB" in logs[0]


def test_a_file_starts_after_the_bounded_wait_when_nothing_else_runs():
    waited, logs = _run(lambda: (1.0, 1.0), others=False)
    assert waited == bfm.ALONE_WAIT_S
    assert "no other file running; starting it" in logs[-1]


def test_unknown_memory_admits():
    with patch.object(bfm, "free_gb", return_value=None):
        assert bfm.fits(1000.0)


def test_free_gb_reads_the_system():
    free = bfm.free_gb()
    assert free is None or (free[0] > 0 and free[1] > 0)
    assert bfm._psutil_free_gb()[1] >= bfm._psutil_free_gb()[0] - 1.0


@pytest.mark.skipif(sys.platform != "win32", reason="GetPerformanceInfo is Windows only")
def test_windows_failure_reads_none():
    with patch("ctypes.windll.psapi.GetPerformanceInfo", return_value=0):
        assert bfm._windows_free_gb() is None


def test_free_gb_tolerates_a_missing_api():
    with patch.object(bfm, "_windows_free_gb", side_effect=OSError), patch.object(bfm, "_psutil_free_gb", side_effect=ImportError):
        assert bfm.free_gb() is None


def _note(order, value):
    order.append(value)
    return 0


def test_admitted_child_waits_for_memory_without_changing_the_job_count(tmp_path):
    gate, order = batch_jobs.MemoryGate(50.0), []
    host = {"cores": 16, "ram_gb": 61.6, "vram_gb": 31.8}
    jobs_before = batch_jobs.job_count(batch_jobs.AUTO, "auto", 52, host)
    with (
        patch.object(bfm, "free_gb", side_effect=[(2.0, 2.0), (40.0, 40.0)]),
        patch.object(bfm.time, "sleep", side_effect=lambda _s: order.append("slept")),
        patch("restore_audio_hybrid._restore_in_child", side_effect=lambda *_a: _note(order, gate.running)),
    ):
        assert restore_audio_hybrid._admitted_child(Path("a.mp4"), 12.0, gate, tmp_path) == 0
    assert order == ["slept", 1]
    assert gate.running == 0
    assert batch_jobs.job_count(batch_jobs.AUTO, "auto", 52, host) == jobs_before == 5
