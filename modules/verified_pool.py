"""One lazy process pool for a whole verified repair (`modules/verified_repair.py`).

Windows starts a worker by importing numpy and scipy again, several seconds a pool, and a tape's repair runs dozens of
waves. The pool opens at the first wave of `PARALLEL_MIN` jobs and serves every later wave of two or more until the
repair ends. Each job is a pure function of its window, so where it runs never changes a sample.
"""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor

MAX_WORKERS = 4
PARALLEL_MIN = 8


class Workers:
    """Runs waves of jobs in order, in this process until one is worth a pool. Use as a context manager."""

    def __init__(self):
        self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)
            self._pool = None

    def map(self, function, jobs):
        """`function` of each job, in the jobs' order."""
        if not self._parallel(len(jobs)):
            return [function(job) for job in jobs]
        return list(self._pool.map(function, jobs))

    def _parallel(self, count):
        """Whether this wave runs in the pool, opening it when the wave is the first large one."""
        if self._pool is None and parallel_ok(count):
            self._pool = ProcessPoolExecutor(max_workers=MAX_WORKERS)
        return self._pool is not None and count > 1


def parallel_ok(count):
    """Whether a wave of `count` jobs may start a process pool here."""
    if count < PARALLEL_MIN or multiprocessing.current_process().daemon:
        return False
    # Executor workers are non-daemonic but already share the outer pool memory budget.
    return multiprocessing.parent_process() is None
