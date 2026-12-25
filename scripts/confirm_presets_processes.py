"""The confirm driver's process listing off Windows: psutil, where pwsh lacks Get-CimInstance Win32_Process.

A failed or empty listing reads as busy (unknown, never idle), as on Windows, with one stderr warning per failure kind
so an idle wait that cannot end says why.
"""

import sys

import psutil

from scripts.confirm_presets_tally import other_jobs

WARNED = set()


def on_windows():
    """True on Windows, where Get-CimInstance lists the processes; elsewhere psutil does."""
    return sys.platform == "win32"


def warn_once(reason):
    """One stderr warning per failure kind."""
    if reason in WARNED:
        return
    WARNED.add(reason)
    print(f"WARNING: the process query failed ({reason}); the machine reads as busy until it works", file=sys.stderr, flush=True)


def busy_portable(failed):
    """The other jobs' command lines from the python processes, `[failed]` when the listing fails or is empty."""
    try:
        lines = python_cmdlines()
    except (psutil.Error, OSError) as exc:
        warn_once(type(exc).__name__)
        return [failed]
    # The driver is a python process itself, so an empty listing is a failed query too.
    if not lines:
        warn_once("no python process listed")
        return [failed]
    return other_jobs(lines)


def python_cmdlines():
    """The command lines of the processes whose name starts with "python" (python, python3, python3.12)."""
    lines = []
    for proc in psutil.process_iter(["name", "cmdline"]):
        if (proc.info.get("name") or "").lower().startswith("python") and proc.info.get("cmdline"):
            lines.append(" ".join(proc.info["cmdline"]))
    return lines
