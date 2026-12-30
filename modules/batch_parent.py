"""A batch child stops when the batch that started it is gone.

The parent restores a folder by starting one child interpreter per file. On 2026-11-29 a batch on a
folder of eight tapes was stopped by ending its parent: its three running children kept going on
their own, with nobody to report them, retry them or keep a second run off their sources. The
parent now hands each child its identity (`PARENT_ENV`: the process id and its start, so a reused id
never passes for it), and the child watches it from a daemon thread. Once the parent no
longer exists the child stops its own subprocesses (ffmpeg, cathar) and exits with
`EXIT_PARENT_GONE`, leaving its work directory for a resume, as any failed run does.
"""

import os
import sys
import threading
from pathlib import Path

PARENT_ENV = "AI_RESTORE_BATCH_PARENT"
# The text interface (modules/tui) is a parent too, but its child is a whole run, not one file of a batch.
INTERFACE_ENV = "AI_RESTORE_INTERFACE_PARENT"
EXIT_PARENT_GONE = 3
POLL_SECONDS = 5.0
# A process's start, read so that it never moves while the process lives and differs for the next process
# given its id. psutil's `create_time()` on Linux adds the boot time, which it derives from the wall clock:
# a clock step moves it. The kernel's own count, clock ticks from boot to the start (field 22 of
# /proc/<pid>/stat), does not. Windows and macOS keep the start time the kernel stored at creation.
_STARTTIME_FIELD = 19  # field 22, counted after the ")" that closes field 2 (the command name)


def _linux_start_ticks(pid, proc=Path("/proc")):
    """The process's start in clock ticks from boot; FileNotFoundError once it is gone."""
    stat = (proc / str(pid) / "stat").read_text(encoding="ascii", errors="replace")
    return stat.rsplit(")", 1)[1].split()[_STARTTIME_FIELD]


def _start_identity(process):
    """A start identity that a clock step leaves alone, compared exactly."""
    if sys.platform.startswith("linux"):
        return f"ticks{_linux_start_ticks(process.pid)}"
    return repr(process.create_time())


def token():
    """This process as a parent: `<pid>:<start identity>`."""
    import psutil

    me = psutil.Process()
    return f"{me.pid}:{_start_identity(me)}"


def alive(parent):
    """Whether the process `parent` (a `token`) still runs; an unreadable token reads alive."""
    import psutil

    try:
        pid, started = parent.split(":", 1)
        process = psutil.Process(int(pid))
        if process.status() == psutil.STATUS_ZOMBIE:
            return False
        return _start_identity(process) == started
    except (psutil.NoSuchProcess, FileNotFoundError):
        return False
    except (ValueError, IndexError, OSError, psutil.Error):
        return True


def _watch(parent, stop, event, interval):
    while not event.wait(interval):
        if not alive(parent):
            stop()
            return


def start_watchdog(stop, env=None, interval=POLL_SECONDS):
    """Watches the parent `env[PARENT_ENV]` (else `env[INTERFACE_ENV]`) names and calls `stop` once it is gone
    (`utils.stop_for_lost_parent`, injected so this module imports nothing of `modules`).

    Returns the thread's stop event, or None outside a batch.
    """
    env = os.environ if env is None else env
    parent = (env.get(PARENT_ENV) or env.get(INTERFACE_ENV, "")).strip()
    if not parent:
        return None
    event = threading.Event()
    threading.Thread(target=_watch, args=(parent, stop, event, interval), name="batch-parent-watchdog", daemon=True).start()
    return event
