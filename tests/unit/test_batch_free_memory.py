"""The batch launcher's free-memory start gate (`modules/batch_free_memory.py`)."""

import sys
import threading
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


def _admit_all(admission, needs, others=lambda: False):
    """Admits every (key, need) from its own thread at once; returns {key: seconds waited}."""
    waited, barrier = {}, threading.Barrier(len(needs))

    def one(key, need):
        barrier.wait()
        waited[key] = admission.admit(key, key, need, others)

    threads = [threading.Thread(target=one, args=item) for item in needs]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    return waited


def test_admission_reserves_what_it_admitted_until_it_settles():
    clock, logs = Clock(), []
    admission = bfm.Admission(clock, clock.sleep, logs.append)
    with patch.object(bfm, "free_gb", return_value=(30.0, 30.0)):
        waited = _admit_all(admission, [("a", 12.0), ("b", 12.0), ("c", 12.0)], others=lambda: True)
    assert sorted(waited.values())[:2] == [0.0, 0.0]
    assert max(waited.values()) >= bfm.SETTLE_S
    assert len(logs) == 1


def test_admission_reservation_ends_with_the_file():
    clock = Clock()
    admission = bfm.Admission(clock, clock.sleep, lambda _m: None)
    with patch.object(bfm, "free_gb", return_value=(30.0, 30.0)):
        admission.admit("a", "a", 12.0, lambda: True)
        admission.admit("b", "b", 12.0, lambda: True)
        assert admission.reserved_gb() == 24.0
        admission.release("a")
        assert admission.reserved_gb() == 12.0
        assert admission.admit("c", "c", 12.0, lambda: True) == 0.0


def test_the_alone_fallback_admits_exactly_one_file():
    clock, starts = Clock(), []
    admission = bfm.Admission(clock, lambda s: _tick(clock, admission, s), lambda _m: None)
    original = admission.admit

    def admit(key, name, need, others):
        waited = original(key, name, need, others)
        starts.append((key, admission.running()))
        return waited

    admission.admit = admit
    with patch.object(bfm, "free_gb", return_value=(1.0, 1.0)):
        waited = _admit_all(admission, [("a", 10.0), ("b", 10.0)])
    assert [running for _key, running in starts] == [1, 1]
    assert sorted(waited.values())[0] == bfm.ALONE_WAIT_S
    assert sorted(waited.values())[1] > 2 * bfm.ALONE_WAIT_S


def _tick(clock, admission, seconds):
    """Advances the fake clock; past three alone-waits the first admitted file ends."""
    clock.sleep(seconds)
    if clock.now > 3 * bfm.ALONE_WAIT_S:
        admission.release("a")
        admission.release("b")
