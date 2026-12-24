"""Memory for the planned whole-tape renders of `two_pass_region_select` (`modules/two_pass_switch.py`).

A planned APL render runs in a child interpreter with a neural model of its own, while this process still holds the
incumbent's model (`separator_cache` keeps it until the file ends). On a card with room for one of them the child runs
out of memory, and its own load retries cannot help: its parent holds what it waits for. So:

- `release_for_child` drops this process's models before such a child starts;
- `with_retry` gives a render that ran out of memory one more try, once every other render of the tape has ended and
  the models are released.

A second failure still fails the file (`memory_guard`: an output must never depend on the memory that happened to be
free), with a message that names `two_pass_region_select`. The retry changes when a render runs, never its settings.
"""

import sys
import traceback
from concurrent.futures import wait

from . import hygiene, memory_guard, oom_report, separator_cache, two_pass_stage_share
from .utils import log_msg

NEURAL_ENGINE = "auto_pure_linear"
REASON_CHARS = 300


def release_models():
    """Drops every held separator and returns the GPU memory PyTorch keeps; nothing to do before PyTorch is loaded."""
    separator_cache.release(force="torch" in sys.modules)


def release_for_child(engine):
    """`release_models` before a child that loads a neural model of its own; a cathar child loads none."""
    if engine == NEURAL_ENGINE:
        release_models()


def out_of_memory(exc):
    """Whether `exc` is a render short of memory; a vanished work file stays the failure it is."""
    if memory_guard.is_vanished_work_file(exc):
        return False
    return memory_guard.is_out_of_memory(exc) or memory_guard.is_unrecoverable_out_of_memory(exc)


def wait_for_others(held):
    """Waits until every queued whole-tape render and preparation of `held` (None: serial) has ended; their results and
    failures stay with their own callers."""
    if held is not None:
        wait([*held.get("futures", {}).values(), *(held.get("prep") or ())])


def first_try(render):
    """`render()` as optional work of the stage share (`two_pass_stage_share.optional_work`)."""
    with two_pass_stage_share.optional_work():
        return render()


def with_retry(name, render, again=None, held=None):
    """`render()`; after running out of memory `again()` (default `render`) once, after `held`'s other renders ended.
    The first try is `first_try` work: running out of memory in it must not fail a render that waits for a shared stage."""
    try:
        return first_try(render)
    except Exception as exc:
        if not out_of_memory(exc):
            raise
        reason = str(exc)[:REASON_CHARS]
        _drop_frames(exc)
    log_msg(
        f"    [Two-pass] WARNING: region candidate {name} ran out of memory ({reason}); once more after the other renders.",
        level="WARNING",
    )
    wait_for_others(held)
    release_models()
    return _last_try(name, again or render)


def optional_prep(name, folder, prepare):
    """`prepare()` into `folder`, removed after: the stage share holds its own copy, and no later step or run reads it.
    Out of memory only costs the head start, since the candidate's render does the same work again itself. Any other
    failure keeps the folder for the next run's sweep, so its files do not read as vanished when it is classified."""
    try:
        first_try(prepare)
    except Exception as exc:
        if not out_of_memory(exc):
            raise
        log_msg(f"    [Two-pass] The early preparation of {name} ran out of memory; its render prepares the tape itself.")
    hygiene.remove_own_tree(folder)


def _drop_frames(exc):
    """The failed render's frames cleared, so they hold no tensor or array through the retry."""
    for link in oom_report.exception_chain(exc):
        traceback.clear_frames(link.__traceback__)


def _last_try(name, render):
    """`render()`; out of memory again fails the file, naming the setting that asks for the render."""
    try:
        return render()
    except Exception as exc:
        if not out_of_memory(exc):
            raise
        raise memory_guard.UnrecoverableOutOfMemory(
            f"{memory_guard.UNRECOVERABLE_MARKER} region candidate {name} ran out of memory twice, the second time after "
            f"the tape's other renders had ended. Close other programs, or set two_pass_region_select: false on this machine. {exc}"
        ) from exc
