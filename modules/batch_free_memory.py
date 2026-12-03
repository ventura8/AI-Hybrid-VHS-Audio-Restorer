"""The batch launcher's start gate on the machine's free memory, beside `batch_jobs.MemoryGate`.

`batch_jobs` sizes the job count to the machine's totals, never its free memory (the user,
2026-11-29), and that stays: this gate never lowers the count and never touches an output. It
only holds a file back, just before its child starts, while the system has less memory free
than the file needs (`batch_jobs.file_ram_gb`) plus `MARGIN_GB`: both the physical RAM
available and the commit headroom (commit limit less committed bytes; `GetPerformanceInfo` on
Windows, available RAM plus free swap elsewhere). Other programs share the machine: on
2026-12-02 a held-out batch of 52 clips planned 5 at a time on 62 GB, other heavy processes held
the memory, and 23 files failed on the exhausted commit limit (numpy "Unable to allocate",
WinError 1455, torch's DefaultCPUAllocator); every one restored on the retry-alone pass (the
user, 2026-12-02: "yes to: batch_jobs auto also check the machine's free memory before starting
each file").

A file waits, re-checking every `POLL_S`, and logs its wait once. With no other file of the
batch running it starts anyway after `ALONE_WAIT_S`, so a batch never stalls on memory it can
never get; that start is logged too. The single-file path never calls this gate.

Free memory is read, never reserved, so `Admission` serialises the batch's admissions: one
file waits at a time, and each admitted file's need stays reserved (subtracted from the free
memory read) until its child ends or `SETTLE_S` has passed, by when the child has allocated.
Without it three files needing 12 GB each could all pass on 30 GB free before any allocated.
Only the file holding the admission can reach the alone fallback, and only while no admitted
file is still running, so that fallback starts exactly one file.
"""

import sys
import threading
import time

MARGIN_GB = 1.0
POLL_S = 5.0
ALONE_WAIT_S = 120.0
SETTLE_S = 60.0
GIB = 2**30


def _windows_free_gb():
    """(physical available, commit headroom) in GB from `GetPerformanceInfo`; None when the call fails."""
    import ctypes
    from ctypes import wintypes

    size_t = ctypes.c_size_t

    class PerformanceInformation(ctypes.Structure):
        """PERFORMANCE_INFORMATION of psapi.h, counts in pages."""

        _fields_ = (
            [("cb", wintypes.DWORD)]
            + [
                (name, size_t)
                for name in (
                    "CommitTotal",
                    "CommitLimit",
                    "CommitPeak",
                    "PhysicalTotal",
                    "PhysicalAvailable",
                    "SystemCache",
                    "KernelTotal",
                    "KernelPaged",
                    "KernelNonpaged",
                    "PageSize",
                )
            ]
            + [(name, wintypes.DWORD) for name in ("HandleCount", "ProcessCount", "ThreadCount")]
        )

    info = PerformanceInformation()
    info.cb = ctypes.sizeof(info)
    if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(info), info.cb):
        return None
    page = info.PageSize / GIB
    return info.PhysicalAvailable * page, (info.CommitLimit - info.CommitTotal) * page


def _psutil_free_gb():
    """(physical available, available plus free swap) in GB from psutil."""
    import psutil

    available = psutil.virtual_memory().available / GIB
    return available, available + psutil.swap_memory().free / GIB


def free_gb():
    """(physical available, commit headroom) in GB; None when the system cannot tell (the gate then admits)."""
    try:
        return _windows_free_gb() if sys.platform == "win32" else _psutil_free_gb()
    except (ImportError, OSError, AttributeError):
        return None


def _no_reservation():
    """No memory reserved for files admitted earlier."""
    return 0.0


def fits(need_gb, reserved_gb=0.0):
    """Whether `need_gb` plus the margin fits both in the physical RAM available and in the commit headroom now,
    less `reserved_gb` held for files admitted but not yet allocated."""
    free = free_gb()
    return free is None or min(free) - reserved_gb >= need_gb + MARGIN_GB


def _sleep(seconds):
    """`time.sleep`, looked up at the call."""
    time.sleep(seconds)


def _gave_up(name, need_gb, others_running, waited_s, log):
    """Whether the file starts without its memory: nothing else of the batch runs and it waited `ALONE_WAIT_S`."""
    if others_running() or waited_s < ALONE_WAIT_S:
        return False
    log(f"[System] {name}: still short of {need_gb:.1f} GB free after {ALONE_WAIT_S:.0f} s with no other file running; starting it.")
    return True


def wait_for_memory(name, need_gb, others_running, log=print, clock=time.monotonic, sleep=_sleep, reserved=_no_reservation):
    """Holds the file `name` until `need_gb` fits in free memory less `reserved()`; returns the seconds waited.

    `others_running()` says whether another file of the batch is running; while none is, the
    file starts anyway once it has waited `ALONE_WAIT_S`. The wait is logged once.
    """
    start = clock()
    if fits(need_gb, reserved()):
        return 0.0
    log(f"[System] {name}: waiting for {need_gb:.1f} GB of free memory (other programs hold it); re-checking every {POLL_S:.0f} s.")
    while not _gave_up(name, need_gb, others_running, clock() - start, log):
        sleep(POLL_S)
        if fits(need_gb, reserved()):
            break
    return clock() - start


class Admission:
    """The batch's admissions, one at a time, each admitted file's need reserved until it settles or ends."""

    def __init__(self, clock=time.monotonic, sleep=_sleep, log=print):
        self._turn = threading.Lock()
        self._book = threading.Lock()
        self._held = {}
        self._clock, self._sleep, self._log = clock, sleep, log

    def reserved_gb(self):
        """The needs of admitted files still running and admitted less than `SETTLE_S` ago."""
        now = self._clock()
        with self._book:
            return sum(need for need, since in self._held.values() if now - since < SETTLE_S)

    def running(self):
        """How many admitted files have not ended."""
        with self._book:
            return len(self._held)

    def admit(self, key, name, need_gb, others_running):
        """Waits for `need_gb` (holding the turn), then reserves it under `key`; returns the seconds waited."""
        with self._turn:
            waited = wait_for_memory(
                name, need_gb, lambda: self.running() > 0 or others_running(), self._log, self._clock, self._sleep, self.reserved_gb
            )
            with self._book:
                self._held[key] = (need_gb, self._clock())
        return waited

    def release(self, key):
        """The file `key` ended: its reservation goes."""
        with self._book:
            self._held.pop(key, None)
