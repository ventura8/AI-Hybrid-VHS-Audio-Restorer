"""Two-pass's cathar renders (CPU) on a worker beside its APL renders (GPU) (`two_pass_concurrent_cathar`).

Before the first group is decided, every cathar render the serial flow will ask for is queued, in group order, on
one worker thread; `two_pass.render` then takes a queued render's result where the serial flow would have rendered it.
Which renders are queued is the serial flow's own rule (`wants_cathar`), each with the strategy the flow scans, so
every render, decision and stitched sample is the serial run's; only the waiting overlaps. The gate still decides in
group order on the main thread. The worker's log lines carry `[G<n> cathar]`, the main thread's `[G<n>]`.

A render queued but never asked for (a group after one with no engine) is cancelled, or finished and left unused, when
the groups end. Its memory is counted by `batch_jobs.concurrent_render_ram_gb`.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

from . import config as cfg
from .log_context import log_prefix

_ACTIVE = {"worker": None}


def enabled():
    """Whether two-pass queues its cathar renders on a worker."""
    return bool(getattr(cfg, "TWO_PASS_CONCURRENT_CATHAR", False))


class Worker:
    """One thread rendering queued cathar renders in order; `take` hands a queued render's future over once."""

    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="two-pass-cathar")
        self._futures = {}

    def submit(self, key, label, task):
        """Queues `task()` under `key`, its log lines prefixed with `label`."""
        self._futures[key] = self._executor.submit(_labelled, label, task)

    def take(self, key):
        """The future queued under `key` (removed), or None."""
        return self._futures.pop(key, None)

    def close(self):
        """Cancels what has not started and waits for what has."""
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._futures.clear()


def _labelled(label, task):
    with log_prefix(label):
        return task()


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
    finally:
        _ACTIVE["worker"] = None
        active.close()


def render_key(folder, engine):
    """The key a render of `engine` into `folder` is queued under."""
    return (str(folder), str(engine))


def take(folder, engine):
    """The queued render of `engine` into `folder`, or None (no worker, or not queued)."""
    active = _ACTIVE["worker"]
    return None if active is None else active.take(render_key(folder, engine))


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
