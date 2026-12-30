"""Per-stage elapsed time in the two-pass log (logging only: no audio and no verdict reads it).

`stage(label)` wraps one step of a run (pass 1, the incumbent render, a group's gate, the stitch, the sync and mux)
and logs `[Two-pass] Timing: <label> <seconds> s` when it ends, also when it raises; `summary()` logs each label's
total and count once the run is done (`timed_run`, which also clears the ear's memos), so a screen's log says where its time went.
"""

import functools
import time
from contextlib import contextmanager

from . import run_status
from .ear import judge_memo, window_pool

_TOTALS = {}


def timed_run(function):
    """A decorator: each call of the function is one two-pass run, with fresh totals and ear memos (`judge_memo`),
    its totals logged at its end."""

    @functools.wraps(function)
    def run(*args, **kwargs):
        reset()
        judge_memo.clear()
        try:
            with window_pool.session():
                return function(*args, **kwargs)
        finally:
            summary()
            judge_memo.clear()
            run_status.end_two_pass()

    return run


def reset():
    """Starts a new run's totals."""
    _TOTALS.clear()


@contextmanager
def stage(label):
    """Times the wrapped block under `label`, which the status line names while it runs (`run_status.stage`)."""
    start = time.perf_counter()
    try:
        with run_status.stage(label):
            yield
    finally:
        elapsed = time.perf_counter() - start
        seconds, count = _TOTALS.get(label, (0.0, 0))
        _TOTALS[label] = (seconds + elapsed, count + 1)
        _log(f"    [Two-pass] Timing: {label} {elapsed:.1f} s")


def timed(label):
    """A decorator: every call of the function is a `stage(label)`."""

    def wrap(function):
        @functools.wraps(function)
        def timed_call(*args, **kwargs):
            with stage(label):
                return function(*args, **kwargs)

        return timed_call

    return wrap


def summary():
    """Logs every label's total seconds and count, the longest first."""
    for label, (seconds, count) in sorted(_TOTALS.items(), key=lambda item: -item[1][0]):
        _log(f"  [Two-pass] Timing total: {label} {seconds:.1f} s over {count}")


def _log(text):
    """`utils.log_msg`, imported on use: `config` imports `two_pass_search`, which imports this module."""
    from .utils import log_msg

    log_msg(text)
