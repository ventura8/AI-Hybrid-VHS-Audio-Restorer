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

import contextvars
import threading
from contextlib import contextmanager

# How often a waiting stage reads the free memory again (other programs free memory without notifying).
POLL_S = 5.0

_COND = threading.Condition()
_HELD = {}
_PAIR = contextvars.ContextVar("tape_pair", default=False)


def _hold_pair(need):
    """Admit the whole schedule atomically, before its workers or children start."""
    available, commit = headroom_gb()
    budget = budget_gb()
    with _COND:
        total = need + sum(_HELD.values())
        if not all(_at_most(total, limit) for limit in (budget, available, commit)):
            return None
        ticket = object()
        _HELD[ticket] = need
        return ticket


@contextmanager
def tape_pair(need):
    """The parent covers the APL, prep and cathar peaks, including preset children."""
    ticket = _hold_pair(need)
    if ticket is None:
        yield False
        return
    token = _PAIR.set(True)
    try:
        yield True
    finally:
        _PAIR.reset(token)
        with _COND:
            _HELD.pop(ticket)
            _COND.notify_all()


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
    return _fits_reading(need_gb, others_held_gb, _reading())


def _reading():
    """(budget, commit headroom) in GiB, read without the lock: system readings, no shared state."""
    return budget_gb(), headroom_gb()[1]


def _fits_reading(need_gb, others_held_gb, reading):
    """`fits` against an already taken `_reading`."""
    if others_held_gb <= 0 or need_gb <= 0:
        return True
    budget, commit = reading
    return _at_most(need_gb + others_held_gb, budget) and _at_most(need_gb, commit)


def _at_most(value, limit):
    """Whether `value` is within `limit`; an unknown limit (None) never refuses."""
    return limit is None or value <= limit


def _try_hold(me, need_gb, reading):
    """Under the lock: holds `need_gb` for thread `me` when it fits beside the others now; whether it did."""
    if not _fits_reading(need_gb, others_gb_locked(me), reading):
        return False
    _HELD[me] = _HELD.get(me, 0.0) + need_gb
    return True


def _wait_turn(label, need_gb):
    """Waits until `need_gb` fits beside the other threads' reservations, then holds it. The machine is read and the
    wait is logged outside the lock; the check and the wait share one critical section, so no release is missed."""
    from .utils import log_msg

    me, logged = threading.get_ident(), False
    while True:
        reading = _reading()
        with _COND:
            if _try_hold(me, need_gb, reading):
                return
            if logged:
                _COND.wait(POLL_S)
                continue
        log_msg(f"    [RAM] {label} ({need_gb:.1f} GB) waits: it does not fit beside the stage running.")
        logged = True


@contextmanager
def reserved(label, need_gb):
    """Holds `need_gb` GiB for the calling thread while the block runs, after waiting for it to fit (`fits`)."""
    if _PAIR.get():
        yield
        return
    need_gb = max(float(need_gb or 0.0), 0.0)
    me = threading.get_ident()
    _wait_turn(label, need_gb)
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
