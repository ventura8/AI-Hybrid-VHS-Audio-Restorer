"""A process Windows could not start for want of commit: wait, retry, never a file failure.

On 2026-12-02 (21:01 and 22:50) two cathar declips beside a batch reached the 124 GB commit
limit (61.6 GB of RAM plus a fixed 64 GB pagefile). Every process started then failed in its
DLL initialisation, 0xC0000142 (exit 3221225794, or -1073741502 as a signed status): ffmpeg in
the batch children and the python of `confirm_trips`. The run recorded 44 of 52 files failed
and an empty verdict; the same commands a minute later succeeded. The condition is transient,
so a command that exits with it is waited for and started again (`retrying`), up to `RETRIES`
times `BACKOFF_S` apart, each retry first waiting (bounded) for `MIN_FREE_COMMIT_GB` of free
commit. A failure that outlasts the retries is never skipped as a stage
(`memory_guard.reraise_unrecoverable`); the run notes it (`seen`), and the app exits
`EXIT_RESOURCE`, so a batch parent or a driver knows to run the file again later.
"""

import subprocess
import time

DLL_INIT_FAILED = 0xC0000142
_CODES = frozenset({DLL_INIT_FAILED, DLL_INIT_FAILED - 2**32})
# The app's exit status for a run that failed only for want of resources (BSD's EX_TEMPFAIL).
EXIT_RESOURCE = 75
RETRIES = 3
BACKOFF_S = 60.0
MIN_FREE_COMMIT_GB = 4.0
COMMIT_WAIT_S = 600.0
POLL_S = 10.0
_seen = []


def is_start_failure_code(code):
    """Whether an exit status is the DLL initialisation failure, unsigned or signed."""
    return code in _CODES


def is_transient_exit(code):
    """Whether a command's exit status says resources were short, not the input: a start failure or EXIT_RESOURCE."""
    return code == EXIT_RESOURCE or is_start_failure_code(code)


def is_start_failure(exc):
    """Whether the failure, or one it was raised from, is a command that exited with the DLL initialisation failure."""
    seen = 0
    while exc is not None and seen < 4:
        if is_start_failure_code(getattr(exc, "returncode", None)):
            return True
        exc, seen = exc.__cause__ or exc.__context__, seen + 1
    return False


def note():
    """Records that this run lost a command to the start failure past its retries."""
    _seen.append(True)


def seen():
    """Whether this run lost a command to the start failure past its retries."""
    return bool(_seen)


def free_commit_gb():
    """The commit headroom in GB (`batch_free_memory.free_gb`); None when the system cannot tell."""
    from . import batch_free_memory

    free = batch_free_memory.free_gb()
    return None if free is None else free[1]


def wait_for_commit(need_gb=MIN_FREE_COMMIT_GB, sleep=time.sleep, clock=time.monotonic, read=None):
    """Waits until `need_gb` of commit is free or `COMMIT_WAIT_S` passed; returns whether it was free."""
    read = read or free_commit_gb
    start = clock()
    while not _commit_free(read(), need_gb):
        if clock() - start >= COMMIT_WAIT_S:
            return False
        sleep(POLL_S)
    return True


def _commit_free(free, need_gb):
    """Whether `free` GB of commit (None: unknown, which never waits) holds `need_gb`."""
    return free is None or free >= need_gb


def _pause(attempt, label, log, sleep):
    """The wait before retry `attempt`: the backoff, then the free commit."""
    log(f"[System] {label}: could not start (0xC0000142, commit exhausted); retry {attempt} of {RETRIES} in {BACKOFF_S:.0f} s.")
    sleep(BACKOFF_S)
    wait_for_commit(sleep=sleep)


def _attempt(start):
    """(status, None) from `start()`, or (None, the CalledProcessError it raised)."""
    try:
        return start(), None
    except subprocess.CalledProcessError as exc:
        return None, exc


def _settle(code, error, failed):
    """Notes a start failure that outlasted the retries; raises `error` or returns `code`."""
    if failed:
        note()
    if error is not None:
        raise error
    return code


def retrying(start, label, log=print, sleep=time.sleep):
    """Runs `start()`, which returns an exit status or raises CalledProcessError, again while it fails to start.

    Returns the last status; a CalledProcessError that outlasts the retries is raised, and noted (`seen`).
    """
    attempt = 0
    while True:
        attempt += 1
        code, error = _attempt(start)
        failed = is_start_failure(error) if error is not None else is_start_failure_code(code)
        if not failed or attempt > RETRIES:
            return _settle(code, error, failed)
        _pause(attempt, label, log, sleep)
