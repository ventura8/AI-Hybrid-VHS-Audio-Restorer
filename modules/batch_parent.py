"""A batch child stops when the batch that started it is gone.

The parent restores a folder by starting one child interpreter per file. On 2026-11-29 a batch on a
folder of eight tapes was stopped by ending its parent: its three running children kept going on
their own, with nobody to report them, retry them or keep a second run off their sources. The
parent now hands each child its identity (`PARENT_ENV`: the process id and its creation time, so a
reused id never passes for it), and the child watches it from a daemon thread. Once the parent no
longer exists the child stops its own subprocesses (ffmpeg, cathar) and exits with
`EXIT_PARENT_GONE`, leaving its work directory for a resume, as any failed run does.
"""

import os
import threading

PARENT_ENV = "AI_RESTORE_BATCH_PARENT"
EXIT_PARENT_GONE = 3
POLL_SECONDS = 5.0


def token():
    """This process as a parent: `<pid>:<creation time>`."""
    import psutil

    me = psutil.Process()
    return f"{me.pid}:{me.create_time()!r}"


def alive(parent):
    """Whether the process `parent` (a `token`) still runs; an unreadable token reads alive."""
    import psutil

    try:
        pid, created = parent.split(":", 1)
        return psutil.Process(int(pid)).create_time() == float(created)
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return False
    except (ValueError, psutil.Error):
        return True


def _stop():
    from .utils import cleanup_subprocesses, log_msg

    log_msg("[System] The batch that started this file has stopped; stopping too.", is_error=True)
    cleanup_subprocesses()
    os._exit(EXIT_PARENT_GONE)


def _watch(parent, stop, event, interval):
    while not event.wait(interval):
        if not alive(parent):
            stop()
            return


def start_watchdog(env=None, stop=None, interval=POLL_SECONDS):
    """Watches the parent `env[PARENT_ENV]` names; returns the thread's stop event, or None outside a batch."""
    parent = (os.environ if env is None else env).get(PARENT_ENV, "").strip()
    if not parent:
        return None
    event = threading.Event()
    threading.Thread(target=_watch, args=(parent, stop or _stop, event, interval), name="batch-parent-watchdog", daemon=True).start()
    return event
