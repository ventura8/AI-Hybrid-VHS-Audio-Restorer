"""Two-pass's cathar renders (CPU) on a worker beside its APL renders (GPU) (`two_pass_concurrent_cathar`).

Before the first group is decided, every cathar render the serial flow will ask for is queued, in group order, on
one worker thread; `two_pass.render` then takes a queued render's result where the serial flow would have rendered it.
Which renders are queued is the serial flow's own rule (`wants_cathar`), each with the strategy the flow scans, so
every render, decision and stitched sample is the serial run's; only the waiting overlaps. The gate still decides in
group order on the main thread. The worker's log lines carry `[G<n> cathar]`, the main thread's `[G<n>]`.

A render queued but never asked for (a group after one with no engine) is cancelled, or finished and left unused, when
the groups end. Its memory is counted by `batch_jobs.concurrent_render_ram_gb`.
"""

import contextvars
import itertools
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

from . import config as cfg
from . import process_watchdog
from .log_context import log_prefix
from .process_owner import owned_by, release, stop
from .utils import log_msg, running_processes

_ACTIVE = {"worker": None}
_OWNERS = itertools.count(1)


def enabled():
    """Whether two-pass queues its cathar renders on a worker."""
    return bool(getattr(cfg, "TWO_PASS_CONCURRENT_CATHAR", False))


# A queued render the worker did not start because the RAM it needs was not free: the main thread renders it.
DEFERRED = object()


class Worker:
    """One thread rendering queued cathar renders in order; `take` hands a queued render's future over once."""

    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="two-pass-cathar")
        self._futures = {}
        # The owner every command of this worker's renders is tagged with, nested pools included (`owned_by`).
        self.owner = ("two-pass-cathar", next(_OWNERS))

    def submit(self, key, label, task, need_gb=0.0):
        """Queues `task()` under `key`, its log lines prefixed with `label`; it is left to the main thread (`DEFERRED`)
        when `need_gb` of RAM is not available, checked first so it never waits out the neural stage for nothing; else
        it waits until `need_gb` fits beside the neural stage's reservation (`ram_reservations.reserved`) and starts."""
        copied = contextvars.copy_context()
        self._futures[key] = self._executor.submit(copied.run, self._run, label, task, need_gb)

    def _run(self, label, task, need_gb):
        from . import ram_reservations

        with owned_by(self.owner), log_prefix(label):
            if not ram_fits(need_gb):
                log_msg(f"    [Two-pass] {need_gb:.1f} GB of RAM is not free: this cathar render waits for the main thread.")
                return DEFERRED
            with ram_reservations.reserved("the concurrent cathar render", need_gb):
                return task()

    def take(self, key):
        """The future queued under `key` (removed), or None."""
        return self._futures.pop(key, None)

    def queued(self, key):
        """Whether `key` is already queued on this worker."""
        return key in self._futures

    def close(self):
        """Waits for every queued render and raises the first unrecoverable failure of one never taken (the others
        are logged)."""
        self._executor.shutdown(wait=True)
        failures = [future.exception() for future in self._futures.values() if future.exception() is not None]
        self._futures.clear()
        _report(failures)

    def abort(self):
        """Unwinding on an error: no command of the worker starts any more, what has not started is cancelled, the
        running render's processes are killed, and the worker is waited for and swept again, so nothing it started
        outlives the groups or writes into a group folder after them."""
        stop(self.owner)
        try:
            kill_thread_processes(self.owner)
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._futures.clear()
            kill_thread_processes(self.owner)
        finally:
            release(self.owner)


def kill_thread_processes(owner):
    """Kills, with their process trees, the running commands tagged `started_by = owner`."""
    for process in running_processes():
        if getattr(process, "started_by", None) == owner:
            process_watchdog.kill_process_tree(process.pid)


def _report(failures):
    from . import memory_guard

    for exc in failures:
        memory_guard.reraise_unrecoverable(exc)
        log_msg(f"    [Two-pass] WARNING: an unused cathar render failed ({exc}).", level="WARNING")


def ram_fits(need_gb):
    """Whether `need_gb` of RAM is available now and fits the commit headroom (`ram_reservations.headroom_gb`: on
    Windows the commit limit less committed), always for no need; a reading the system cannot give does not refuse."""
    if need_gb <= 0:
        return True
    from . import ram_reservations

    available, commit = ram_reservations.headroom_gb()
    return all(reading is None or reading >= need_gb for reading in (available, commit))


@contextmanager
def worker():
    """The active worker for the groups' renders (None when the switch is off), closed when the groups end."""
    if not enabled():
        yield None
        return
    active = Worker()
    _ACTIVE["worker"] = active
    try:
        yield active
    except BaseException:
        active.abort()
        raise
    else:
        active.close()
    finally:
        _ACTIVE["worker"] = None


def runs_beside(cathar_seconds, longest_seconds):
    """Whether a cathar render of `cathar_seconds` starts on the worker: its peak (`cathar_render_need_gb`) and the
    APL chain's own peak on the longest group fit the machine's RAM together (`batch_jobs.concurrent_render_fits`).
    Otherwise the serial flow renders it after the APL render, on the main thread; only the scheduling changes, never
    a sample."""
    from . import batch_jobs

    total = batch_jobs.total_ram_gb()
    need = cathar_render_need_gb(cathar_seconds, total)
    return batch_jobs.concurrent_render_fits(need, longest_seconds, total)


STEREO = 2


def cathar_render_need_gb(seconds, total_gb):
    """A stereo cathar group render's peak, its declip's, over the render's 1 GB base: the need of the path the render
    itself takes (`cathar_declip_split.declip_need_gb`, the same `declips_in_chunks` decision), the whole file at 45
    GB per hour or the chunk-bounded need."""
    from . import batch_jobs, cathar_declip_split

    return batch_jobs.CATHAR_RENDER_BASE_GB + cathar_declip_split.declip_need_gb(seconds, STEREO, total_gb)


def chunked_declip_need_gb(seconds):
    """The stereo chunked declip's RAM (`cathar_declip_split.chunked_need_gb`)."""
    from . import cathar_declip_split

    return cathar_declip_split.chunked_need_gb(seconds, STEREO)


def render_key(folder, engine):
    """The key a render of `engine` into `folder` is queued under."""
    return (str(folder), str(engine))


def take(folder, engine):
    """The queued render of `engine` into `folder`, or None (no worker, or not queued)."""
    active = _ACTIVE["worker"]
    return None if active is None else active.take(render_key(folder, engine))


def abort_active():
    """Aborts the active worker (an early end of the groups): nothing queued runs on."""
    active = _ACTIVE["worker"]
    if active is not None:
        active.abort()


def active_worker():
    """The worker of the current groups, or None."""
    return _ACTIVE["worker"]


def wants_cathar(engine, skip_own_case, ear_pick, cathar):
    """Whether the serial flow renders cathar for a group: `engine` the rule's (None: no render), `skip_own_case`
    whether the incumbent stands for the engine's own render, `ear_pick` whether both engines render, `cathar` its
    name."""
    if engine is None:
        return False
    if skip_own_case:
        return ear_pick and engine != cathar
    return ear_pick or engine == cathar


def group_label(index, suffix=""):
    """The log prefix of group `index` (0-based): `[G1] ` or `[G1 cathar] `."""
    return f"[G{index + 1}{' ' + suffix if suffix else ''}] "
