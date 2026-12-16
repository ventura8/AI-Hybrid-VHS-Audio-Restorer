"""A hang watchdog for a child process: after its timeout it kills the child's whole process tree.

`utils.run_command_with_progress(timeout=...)` arms one around a command; the caller raises
`subprocess.TimeoutExpired` when it fired.
"""

import contextlib
import subprocess
import threading

import psutil


def kill_process_tree(pid):
    """Kills the process `pid` and every descendant, children first; a process already gone is skipped."""
    try:
        parent = psutil.Process(pid)
        tree = parent.children(recursive=True) + [parent]
    except psutil.Error:
        return
    for process in tree:
        with contextlib.suppress(psutil.Error):
            process.kill()


class Watchdog:
    """Kills `pid`'s tree once `timeout` seconds pass inside the `with` block; no timeout arms nothing."""

    def __init__(self, pid, timeout):
        self.pid, self.timeout, self.fired, self._timer = pid, timeout, False, None

    def _expire(self):
        self.fired = True
        kill_process_tree(self.pid)

    def __enter__(self):
        if self.timeout:
            self._timer = threading.Timer(self.timeout, self._expire)
            self._timer.daemon = True
            self._timer.start()
        return self

    def __exit__(self, *_exc):
        if self._timer is not None:
            self._timer.cancel()
        return False


def watched(process, cmd, timeout, drain, forget):
    """`drain()`'s result once `process` exits; raises `subprocess.TimeoutExpired` (after `forget(process)`) when the
    watchdog killed its tree first."""
    with Watchdog(process.pid, timeout) as watchdog:
        result = drain()
        process.wait()
    if watchdog.fired:
        forget(process)
        raise subprocess.TimeoutExpired(cmd, timeout, output="".join(result))
    return result
