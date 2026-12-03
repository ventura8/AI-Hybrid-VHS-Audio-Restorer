"""Two-pass's cathar renders (CPU) on a worker beside its APL renders (GPU) (`two_pass_concurrent_cathar`).

Before the first group is decided, every cathar render the serial flow will ask for is queued, in group order, on
one worker thread; `two_pass.render` then takes a queued render's result where the serial flow would have rendered it.
Which renders are queued is the serial flow's own rule (`wants_cathar`), each with the strategy the flow scans, so
every render, decision and stitched sample is the serial run's; only the waiting overlaps. The gate still decides in
group order on the main thread. The worker's log lines carry `[G<n> cathar]`, the main thread's `[G<n>]`.

A render queued but never asked for (a group after one with no engine) is cancelled, or finished and left unused, when
the groups end. Its memory is counted by `batch_jobs.concurrent_render_ram_gb`.
"""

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
        """Queues `task()` under `key`, its log lines prefixed with `label`; it first waits until `need_gb` fits beside
        the neural stage's reservation (`ram_reservations.reserved`), then starts only while `need_gb` of RAM is
        available, else it is left to the main thread (`DEFERRED`)."""
        self._futures[key] = self._executor.submit(self._run, label, task, need_gb)

    def _run(self, label, task, need_gb):
        from . import ram_reservations

        with owned_by(self.owner), log_prefix(label), ram_reservations.reserved("the concurrent cathar render", need_gb):
            if not ram_fits(need_gb):
                log_msg(f"    [Two-pass] {need_gb:.1f} GB of RAM is not free: this cathar render waits for the main thread.")
                return DEFERRED
            return task()

    def take(self, key):
        """The future queued under `key` (removed), or None."""
        return self._futures.pop(key, None)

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
    """Whether `need_gb` of RAM is available now (always, for no need)."""
    if need_gb <= 0:
        return True
    import psutil

    return psutil.virtual_memory().available / 2**30 >= need_gb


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
    """A stereo cathar group render's peak, its declip's: the whole-file need (`CATHAR_RAM_GB_PER_HOUR`, 45 GB per
    hour) unless declip runs in time chunks (`cathar_declip_chunked`, or `cathar_declip_split.needs_chunks` because
    the whole file would not fit `total_gb`); then the chunk-bounded need (`chunked_declip_need_gb`). Over the
    render's 1 GB base."""
    from . import batch_jobs, cathar_declip_split

    seconds = max(seconds or 0.0, 0.0)
    whole = cathar_declip_split.whole_need_gb(seconds, 1.0, STEREO)
    if _declips_in_chunks(whole, total_gb):
        whole = min(whole, chunked_declip_need_gb(seconds))
    return batch_jobs.CATHAR_RENDER_BASE_GB + whole


def _declips_in_chunks(whole_gb, total_gb):
    """Whether cathar's declip will chunk: switched on, or the whole-file need over the machine (`needs_chunks`)."""
    if getattr(cfg, "CATHAR_DECLIP_CHUNKED", False):
        return True
    return total_gb is not None and whole_gb > total_gb


def chunked_declip_need_gb(seconds):
    """The chunked declip's RAM: one mono part per physical core at once (`cathar_declip_split.worker_count`), each of
    one chunk's length (`cathar_declip_chunk_minutes`), two channels' parts in all."""
    from . import batch_jobs, cathar_declip_split

    chunk = min(seconds, float(getattr(cfg, "CATHAR_DECLIP_CHUNK_MINUTES", 5.0)) * 60.0)
    if chunk <= 0:
        return 0.0
    parts = STEREO * int(-(-seconds // chunk))
    return min(parts, batch_jobs.physical_cores()) * cathar_declip_split.part_need_gb(chunk, 1.0)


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
