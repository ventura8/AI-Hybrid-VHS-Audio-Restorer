"""RAM reservations of the heavy stages that may run at once in one restoring process.

Two-pass's concurrent cathar render (`two_pass_concurrency`, a worker thread) and the APL chain's neural stage (the
main thread, `denoise_chunking`'s chunk, about half the machine's RAM) each reserve their peak here before they start.
A stage waits while another holds a reservation and the two peaks do not fit together: in the RAM the machine leaves
to jobs (`batch_jobs.ram_budget_gb`) and in the commit headroom (available RAM plus free page file). A stage alone
never waits, so a lone stage runs exactly as before. Only the order in time changes, never an input, a setting or a
sample.

`others_gb()` is what the other threads have reserved. A reservation is compared with the machine's budget, never
subtracted from the RAM available now (a stage that has allocated its reservation is already missing from that
reading, so subtracting it would count it twice). cathar's whole-file declip reserves through `topped_up` before it
starts; its path (whole or chunked) never depends on the free RAM (`cathar_declip_split.declips_in_chunks`).

Units: GiB (2**30 bytes), as `batch_jobs.total_ram_gb` and every RAM model in `batch_jobs` read them.
"""

import threading
from contextlib import contextmanager

# How often a waiting stage reads the free memory again (other programs free memory without notifying).
POLL_S = 5.0

_COND = threading.Condition()
_HELD = {}


def others_gb():
    """The GiB reserved by every thread but the calling one."""
    with _COND:
        return others_gb_locked(threading.get_ident())


def headroom_gb():
    """(available RAM, commit headroom) in GiB, `batch_free_memory.free_gb`'s reading (on Windows `GetPerformanceInfo`:
    commit limit less committed, never available RAM plus free swap), or (None, None) when the system cannot tell."""
    from . import batch_free_memory

    return batch_free_memory.free_gb() or (None, None)


def budget_gb():
    """The RAM the machine leaves to jobs (`batch_jobs.ram_budget_gb`), in GiB; None when unknown."""
    from . import batch_jobs

    return batch_jobs.ram_budget_gb({"ram_gb": batch_jobs.total_ram_gb()})


def fits(need_gb, others_held_gb):
    """Whether a stage of `need_gb` may start beside the `others_held_gb` other stages hold: always when none is held."""
    if others_held_gb <= 0 or need_gb <= 0:
        return True
    return _within_budget(need_gb + others_held_gb) and _within_commit(need_gb)


def _within_budget(total_gb):
    budget = budget_gb()
    return budget is None or total_gb <= budget


def _within_commit(need_gb):
    _available, commit = headroom_gb()
    return commit is None or need_gb <= commit


def _wait_turn(need_gb):
    """Under the lock: waits until `need_gb` fits beside the other threads' reservations, then holds it."""
    me = threading.get_ident()
    while not fits(need_gb, others_gb_locked(me)):
        _COND.wait(POLL_S)
    _HELD[me] = _HELD.get(me, 0.0) + need_gb


@contextmanager
def reserved(label, need_gb):
    """Holds `need_gb` GiB for the calling thread while the block runs, after waiting for it to fit (`fits`)."""
    from .utils import log_msg

    need_gb = max(float(need_gb or 0.0), 0.0)
    me = threading.get_ident()
    with _COND:
        if not fits(need_gb, others_gb_locked(me)):
            log_msg(f"    [RAM] {label} ({need_gb:.1f} GB) waits: it does not fit beside the stage running.")
        _wait_turn(need_gb)
    try:
        yield
    finally:
        with _COND:
            left = _HELD.get(me, 0.0) - need_gb
            if left > 1e-9:
                _HELD[me] = left
            else:
                _HELD.pop(me, None)
            _COND.notify_all()


@contextmanager
def topped_up(label, need_gb):
    """`reserved` for what `need_gb` exceeds the calling thread's own reservation (a concurrent cathar render already
    holds its declip's peak), so one stage is never reserved twice."""
    with _COND:
        own = _HELD.get(threading.get_ident(), 0.0)
    with reserved(label, max(float(need_gb or 0.0) - own, 0.0)):
        yield


def held_gb():
    """Every thread's reservation, {thread ident: GiB}, a copy."""
    with _COND:
        return dict(_HELD)


def others_gb_locked(me):
    """`others_gb` for thread `me`, the lock already held."""
    return sum(gb for ident, gb in _HELD.items() if ident != me)
