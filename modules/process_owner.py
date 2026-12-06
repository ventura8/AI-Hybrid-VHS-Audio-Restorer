"""The owner a started command is tagged with (`started_by`), and the owners whose commands no longer start.

A command's owner is the starting thread's ident unless a caller set one (`owned_by`): a two-pass worker sets its
own for each render, and a pool started inside that render (cathar's per-channel declip) carries it into its
threads, so an abort of the worker finds and kills every command of the render, the pool's included.
`utils._start_process` refuses a stopped owner's command under the launch lock (`stop`).
"""

import contextlib
import contextvars
import threading

_OWNER = contextvars.ContextVar("process_owner", default=None)
# Held while a command starts and registers (`utils._start_process`) and while an owner is stopped, so once `stop`
# returns each command of the owner is registered, where a kill finds it, and no other starts.
LAUNCH_LOCK = threading.Lock()
# The owners whose commands no longer start.
STOPPED = set()
# Set, under LAUNCH_LOCK, once the whole run is stopping (`utils.refuse_new_processes`): no command starts from then on. It lives here,
# not in `utils`, so `process_start.stopping` reads it without importing `utils`, which imports `process_start`.
REFUSING = False


def current():
    """The owner this thread's commands are tagged with."""
    owner = _OWNER.get()
    return threading.get_ident() if owner is None else owner


@contextlib.contextmanager
def owned_by(owner):
    """Commands started in this block (this thread or context) are tagged `started_by = owner`."""
    token = _OWNER.set(owner)
    try:
        yield
    finally:
        _OWNER.reset(token)


def stop(owner):
    """From now on no command of `owner` starts; a launch under way finishes registering first."""
    with LAUNCH_LOCK:
        STOPPED.add(owner)


def release(owner):
    """Lets `owner`'s commands start again (its work is over)."""
    with LAUNCH_LOCK:
        STOPPED.discard(owner)
