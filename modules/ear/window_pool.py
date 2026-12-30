"""The ear's per-window work on a process pool, for one two-pass run (`two_pass_timing.timed_run` opens and closes it).

A 50 minute tape is about 400 judged windows a version and 150 click blocks. Each is a pure function of its own
samples, and the interpreter lock kept them on about one core, so the gate took longer than a render. Here each window
goes to a worker process, which reads its own samples from the judge's scratch files (`judge.Scratch`), and the
results come back in the windows' order: every reading is the serial float (`tests/unit/test_ear_window_pool.py`).

Outside a run, for signals held in RAM, for a short file, in a worker, or without the RAM for two workers, `run`
returns None and the caller reads the windows itself. A pool that breaks does the same: it costs time, never a reading.
"""

import multiprocessing
import os
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from modules import run_status

MAX_WORKERS = 12
MIN_JOBS = 48
WORKER_RAM_GB = 0.8
_STATE = {"open": False, "pool": None, "refused": False}
_LOCK = threading.Lock()


@dataclass(frozen=True)
class FileSpan:
    """One disk-backed 1-D array: its file, dtype, first byte and length."""

    path: str
    dtype: str
    offset: int
    length: int

    def read(self, start, stop):
        """Samples `[start, stop)`, read into RAM so that no worker keeps the file mapped."""
        dtype = np.dtype(self.dtype)
        return np.fromfile(self.path, dtype=dtype, count=stop - start, offset=self.offset + start * dtype.itemsize)


@contextmanager
def session():
    """The run the pool lives for; the workers start at the first file worth them and stop at its end."""
    with _LOCK:
        _STATE.update(open=True, refused=False)
    try:
        yield
    finally:
        _close()


def _close():
    with _LOCK:
        pool, _STATE["pool"], _STATE["open"] = _STATE["pool"], None, False
    if pool is not None:
        pool.shutdown(cancel_futures=True)


def run(function, arrays, jobs):
    """`[function([array[start:stop] of each array], extra)]` for each `(start, stop, extra)` of `jobs`, in order; None when
    the caller is to do it itself. `function` is a module's own, and pure."""
    files = [file_span(array) for array in arrays]
    pool = _pool(len(jobs)) if all(files) else None
    return None if pool is None else _mapped(pool, [(function, files, job) for job in jobs])


def _mapped(pool, tasks):
    """The tasks' results in order, or None when the pool broke."""
    try:
        return list(run_status.counted(pool.map(_work, tasks, chunksize=2), len(tasks)))
    except (BrokenProcessPool, MemoryError) as exc:
        _give_up(exc)
        return None


def _give_up(exc):
    """No pool for the rest of the run: its workers ran short of memory or were stopped."""
    from modules.utils import log_msg

    with _LOCK:
        _STATE["refused"] = True
    log_msg(f"    [Two-pass] The ear's worker processes stopped ({type(exc).__name__}); its windows are read on this one.")


def file_span(array):
    """The `FileSpan` of a contiguous view on an `np.memmap`; None for any other array."""
    root = _root_map(array)
    if root is None or array.ndim != 1 or not array.flags["C_CONTIGUOUS"] or not len(array):
        return None
    first = array.__array_interface__["data"][0] - root.__array_interface__["data"][0]
    return FileSpan(str(root.filename), array.dtype.str, int(root.offset) + first, len(array))


def _root_map(array):
    """The `np.memmap` that opened the file `array` is a view of, or None."""
    while isinstance(getattr(array, "base", None), np.ndarray):
        array = array.base
    return array if isinstance(array, np.memmap) and array.filename is not None else None


def _pool(count):
    """The run's pool, started now when `count` jobs are worth it; None when there is none to use."""
    if count < MIN_JOBS or multiprocessing.parent_process() is not None:
        return None
    with _LOCK:
        return _held_pool() if _STATE["open"] and not _STATE["refused"] else None


def _held_pool():
    """The pool this run started, or a new one."""
    if _STATE["pool"] is None:
        _STATE["pool"] = _started()
    return _STATE["pool"]


def _started():
    """A new pool, or None (and no further try in this run) when two workers do not fit."""
    from modules.ear import hiss_floor

    workers = _workers()
    if workers < 2:
        _STATE["refused"] = True
        return None
    return ProcessPoolExecutor(max_workers=workers, initializer=_start_worker, initargs=(hiss_floor.L_CRIT_DB,))


def _workers():
    """Half the logical CPUs up to `MAX_WORKERS`, fewer when their RAM is not free; 1 with `two_pass_parallel` off."""
    from modules import two_pass_concurrency, two_pass_parallel

    count = min(MAX_WORKERS, (os.cpu_count() or 1) // 2) if two_pass_parallel.enabled() else 1
    while count > 1 and not two_pass_concurrency.ram_fits(count * WORKER_RAM_GB):
        count -= 1
    return count


def _start_worker(critical_db):
    """A worker reads at the parent's playback level, and stops with its parent."""
    from modules.ear import hiss_floor

    hiss_floor.L_CRIT_DB = critical_db
    threading.Thread(target=_stop_with_parent, daemon=True).start()


def _stop_with_parent():
    parent = multiprocessing.parent_process()
    if parent is not None:
        parent.join()
        os._exit(1)


def _work(task):
    """One job in a worker; the memo of its spectra is dropped, since no later job reads the same window."""
    from modules.ear import judge_memo

    function, files, (start, stop, extra) = task
    try:
        return function([file.read(start, stop) for file in files], extra)
    finally:
        judge_memo.clear()
