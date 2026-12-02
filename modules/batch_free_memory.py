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
"""

import sys
import time

MARGIN_GB = 1.0
POLL_S = 5.0
ALONE_WAIT_S = 120.0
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


def fits(need_gb):
    """Whether `need_gb` plus the margin fits both in the physical RAM available and in the commit headroom now."""
    free = free_gb()
    return free is None or min(free) >= need_gb + MARGIN_GB


def _sleep(seconds):
    """`time.sleep`, looked up at the call."""
    time.sleep(seconds)


def _gave_up(name, need_gb, others_running, waited_s, log):
    """Whether the file starts without its memory: nothing else of the batch runs and it waited `ALONE_WAIT_S`."""
    if others_running() or waited_s < ALONE_WAIT_S:
        return False
    log(f"[System] {name}: still short of {need_gb:.1f} GB free after {ALONE_WAIT_S:.0f} s with no other file running; starting it.")
    return True


def wait_for_memory(name, need_gb, others_running, log=print, clock=time.monotonic, sleep=_sleep):
    """Holds the file `name` until `need_gb` fits in free memory; returns the seconds waited.

    `others_running()` says whether another file of the batch is running; while none is, the
    file starts anyway once it has waited `ALONE_WAIT_S`. The wait is logged once.
    """
    start = clock()
    if fits(need_gb):
        return 0.0
    log(f"[System] {name}: waiting for {need_gb:.1f} GB of free memory (other programs hold it); re-checking every {POLL_S:.0f} s.")
    while not _gave_up(name, need_gb, others_running, clock() - start, log):
        sleep(POLL_S)
        if fits(need_gb):
            break
    return clock() - start
