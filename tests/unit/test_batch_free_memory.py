"""The batch launcher's free-memory start gate (`modules/batch_free_memory.py`)."""

import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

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


@pytest.mark.usefixtures("group_engines")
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


def test_admission_holds_the_third_file_until_one_ends():
    clock, logs = Clock(), []
    admission = bfm.Admission(clock, lambda s: _end_a_late(clock, admission, s), logs.append, rss_gb=lambda _k: 0.0)
    with patch.object(bfm, "free_gb", return_value=(30.0, 30.0)):
        waited = _admit_all(admission, [("a", 12.0), ("b", 12.0), ("c", 12.0)], others=lambda: True)
    assert sorted(waited.values())[:2] == [0.0, 0.0]
    assert max(waited.values()) >= 600.0
    assert len(logs) == 1


def _end_a_late(clock, admission, seconds):
    """Advances the fake clock; at 600 s (long after any settling time) the earliest admitted file ends."""
    clock.sleep(seconds)
    if clock.now >= 600.0:
        admission.release(next(iter(admission._held)))


class FakeRss:
    """A child tree's resident GB per key, set by the test."""

    def __init__(self):
        self.gb = {}

    def __call__(self, key):
        return self.gb.get(key, 0.0)


def _two_admitted(rss):
    admission = bfm.Admission(Clock(), Clock().sleep, lambda _m: None, rss_gb=rss)
    # The machine's real free memory never decides: a runner with under 21 GB free waited forever here (CI, PR #28).
    with patch.object(bfm, "free_gb", return_value=(64.0, 64.0)):
        admission.admit("a", "a", 12.0, lambda: True)
        admission.admit("b", "b", 8.0, lambda: True)
    return admission


def test_late_allocation_keeps_the_whole_need_reserved():
    rss = FakeRss()
    admission = _two_admitted(rss)
    rss.gb = {"a": 0.5, "b": 0.0}
    assert admission.reserved_gb() == 19.5


def test_early_allocation_reserves_only_the_rest():
    rss = FakeRss()
    admission = _two_admitted(rss)
    rss.gb = {"a": 9.0, "b": 2.0}
    assert admission.reserved_gb() == 9.0


def test_a_child_that_ends_reserves_nothing():
    rss = FakeRss()
    admission = _two_admitted(rss)
    rss.gb = {"a": 4.0}
    admission.release("b")
    assert admission.running() == 1
    assert admission.reserved_gb() == 8.0


def test_rss_above_the_need_reserves_nothing_and_never_frees_another_files_share():
    rss = FakeRss()
    admission = _two_admitted(rss)
    rss.gb = {"a": 30.0, "b": 3.0}
    assert admission.reserved_gb() == 5.0


def test_child_tree_rss_sums_the_children_restoring_the_key():
    leaf = _proc(["x"], 1 * bfm.GIB)
    mine = _proc(["python", "app.py", "tape.mov"], 2 * bfm.GIB, [leaf])
    other = _proc(["python", "app.py", "other.mov"], 5 * bfm.GIB)
    me = _proc([], 0, [mine, other])
    with patch("psutil.Process", return_value=me):
        assert bfm.child_tree_rss_gb(Path("tape.mov")) == 3.0


def test_child_tree_rss_counts_zero_for_vanished_processes():
    import psutil

    gone = _proc(["tape.mov"], 0)
    gone.memory_info.side_effect = psutil.NoSuchProcess(1)
    denied = _proc([], 0)
    denied.cmdline.side_effect = psutil.AccessDenied(2)
    broken = _proc(["tape.mov"], 1 * bfm.GIB)
    broken.children.side_effect = psutil.NoSuchProcess(3)
    me = _proc([], 0, [gone, denied, broken])
    with patch("psutil.Process", return_value=me):
        assert bfm.child_tree_rss_gb("tape.mov") == 0.0
    with patch("psutil.Process", side_effect=OSError):
        assert bfm.child_tree_rss_gb("tape.mov") == 0.0


def _proc(cmdline, rss, children=()):
    proc = MagicMock()
    proc.cmdline.return_value = cmdline
    proc.memory_info.return_value.rss = rss
    proc.children.return_value = list(children)
    return proc


def test_admission_reservation_ends_with_the_file():
    clock = Clock()
    admission = bfm.Admission(clock, clock.sleep, lambda _m: None, rss_gb=lambda _k: 0.0)
    with patch.object(bfm, "free_gb", return_value=(30.0, 30.0)):
        admission.admit("a", "a", 12.0, lambda: True)
        admission.admit("b", "b", 12.0, lambda: True)
        assert admission.reserved_gb() == 24.0
        admission.release("a")
        assert admission.reserved_gb() == 12.0
        assert admission.admit("c", "c", 12.0, lambda: True) == 0.0


def test_the_alone_fallback_admits_exactly_one_file():
    clock, starts = Clock(), []
    admission = bfm.Admission(clock, lambda s: _tick(clock, admission, s), lambda _m: None, rss_gb=lambda _k: 0.0)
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
