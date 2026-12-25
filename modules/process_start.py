"""A process Windows could not start for want of commit: wait, retry, never a file failure.

On 2026-12-02 (21:01 and 22:50) two cathar declips beside a batch reached the 124 GB commit
limit (61.6 GB of RAM plus a fixed 64 GB pagefile). Every process started then failed in its
DLL initialisation, 0xC0000142 (exit 3221225794, or -1073741502 as a signed status): ffmpeg in
the batch children and the python of `confirm_trips`. The run recorded 44 of 52 files failed
and an empty verdict; the same commands a minute later succeeded. The condition is transient,
so a command that exits with it is waited for and started again (`retrying`), up to `RETRIES`
times `BACKOFF_S` apart, each retry first waiting (bounded) for `MIN_FREE_COMMIT_GB` of free
commit. A failure that outlasts the retries is never skipped as a stage
(`memory_guard.reraise_unrecoverable`); a file that fails for it is noted (`note`, reset per file by
`begin_file`, counted by `end_file`), and the app exits `EXIT_RESOURCE` only when a failed file was lost that
way, so a batch parent or a driver knows to run the file again later. Popen's own WinError 1455 (the paging
file too small) is the same condition. Every wait polls in `STEP_S` steps and ends once the run is stopping.
"""

import logging
import os
import subprocess
import time

DLL_INIT_FAILED = 0xC0000142
_CODES = frozenset({DLL_INIT_FAILED, DLL_INIT_FAILED - 2**32})
# Popen's own refusal when the paging file is too small to start a process (ERROR_COMMITMENT_LIMIT).
COMMITMENT_LIMIT = 1455
# The app's exit status for a run that failed only for want of resources (BSD's EX_TEMPFAIL).
EXIT_RESOURCE = 75
RETRIES = 3
BACKOFF_S = 60.0
MIN_FREE_COMMIT_GB = 4.0
COMMIT_WAIT_S = 600.0
POLL_S = 10.0
# The longest single sleep of a wait: a stopping run (`stopping`) ends the wait within it.
STEP_S = 1.0
_LOG = logging.getLogger(__name__)
# The current file's start failure (`note`, reset by `begin_file`) and the run's failed files lost to one (`seen`).
_file = []
_seen = []


def is_start_failure_code(code):
    """Whether an exit status is the DLL initialisation failure, unsigned or signed."""
    return code in _CODES


def is_transient_exit(code):
    """Whether a command's exit status says resources were short, not the input: a start failure or EXIT_RESOURCE."""
    return code == EXIT_RESOURCE or is_start_failure_code(code)


def _one_start_failure(exc):
    """Whether `exc` itself is a command that exited with the DLL initialisation failure, or a Popen refused for want
    of commit (WinError 1455)."""
    return is_start_failure_code(getattr(exc, "returncode", None)) or getattr(exc, "winerror", None) == COMMITMENT_LIMIT


def exception_chain(exc, *, include_context=False):
    """Follow explicit causes once each, optionally following context where no cause was set."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or (exc.__context__ if include_context else None)


def is_start_failure(exc):
    """Whether the failure, or one it was explicitly raised from (`__cause__`, never the `__context__` it was merely
    raised during), is a start failure (`_one_start_failure`)."""
    return any(_one_start_failure(link) for link in exception_chain(exc))


def begin_file():
    """A new file starts: the previous file's start failure no longer counts for it."""
    _file.clear()


def note():
    """Records that the current file failed for a start failure past its retries (`memory_guard._must_fail`)."""
    _file.append(True)


def end_file(ok):
    """The current file ended; a failed one that lost a command to a start failure counts for the run (`seen`)."""
    if not ok and _file:
        note_failed_file()
    _file.clear()


def note_failed_file():
    """Records that the run lost a whole file to a start failure (a batch parent's child that never started)."""
    _seen.append(True)


def seen():
    """Whether this run lost a file to the start failure past its retries."""
    return bool(_seen)


def free_commit_gb():
    """The commit headroom in GB (`batch_free_memory.free_gb`); None when the system cannot tell."""
    from . import batch_free_memory

    free = batch_free_memory.free_gb()
    return None if free is None else free[1]


def stopping():
    """Whether the run is stopping: no command starts any more (`utils.refuse_new_processes`), this thread's owner was
    stopped (`process_owner.stop`), or the batch that started this process is gone."""
    from . import batch_parent, process_owner

    if process_owner.REFUSING or process_owner.current() in process_owner.STOPPED:
        return True
    parent = os.environ.get(batch_parent.PARENT_ENV, "").strip()
    return bool(parent) and not batch_parent.alive(parent)


def nap(seconds, sleep):
    """Sleeps `seconds` in steps of at most STEP_S; returns False as soon as the run is stopping."""
    left = seconds
    while left > 0:
        if stopping():
            return False
        step = min(STEP_S, left)
        (sleep or time.sleep)(step)
        left -= step
    return not stopping()


def wait_for_commit(need_gb=MIN_FREE_COMMIT_GB, sleep=None, clock=time.monotonic, read=None):
    """Waits until `need_gb` of commit is free, `COMMIT_WAIT_S` passed or the run is stopping; returns whether it was
    free. A timeout is logged as a WARNING."""
    read = read or free_commit_gb
    start = clock()
    while not _commit_free(read(), need_gb):
        if clock() - start >= COMMIT_WAIT_S:
            _LOG.warning("Commit still short after %.0f s (need %.1f GB free); going on.", COMMIT_WAIT_S, need_gb)
            return False
        if not nap(POLL_S, sleep):
            return False
    return True


def _commit_free(free, need_gb):
    """Whether `free` GB of commit (None: unknown, which never waits) holds `need_gb`."""
    return free is None or free >= need_gb


def _pause(attempt, label, log, sleep):
    """The wait before retry `attempt`: the backoff, then the free commit; returns False when the run is stopping."""
    log(f"[System] {label}: could not start (0xC0000142, commit exhausted); retry {attempt} of {RETRIES} in {BACKOFF_S:.0f} s.")
    if not nap(BACKOFF_S, sleep):
        return False
    wait_for_commit(sleep=sleep)
    return not stopping()


def _attempt(start):
    """(status, None) from `start()`, or (None, the CalledProcessError, or Popen's commitment-limit OSError, it raised)."""
    try:
        return start(), None
    except subprocess.CalledProcessError as exc:
        return None, exc
    except OSError as exc:
        if getattr(exc, "winerror", None) != COMMITMENT_LIMIT:
            raise
        return None, exc


def _settle(code, error):
    """Raises `error` or returns `code`; the file's failure, if any, is recorded where it fails (`memory_guard`)."""
    if error is not None:
        raise error
    return code


def _gives_up(code, error, attempt):
    """Whether attempt `attempt`'s outcome ends the retries: not a start failure, or the last retry spent."""
    failed = is_start_failure(error) if error is not None else is_start_failure_code(code)
    return not failed or attempt > RETRIES


def retrying(start, label, log=print, sleep=None):
    """Runs `start()`, which returns an exit status (or the output tail of a command that
    succeeded) or raises CalledProcessError, again while it fails to start.

    Returns the last status; a failure that outlasts the retries, or meets a stopping run, is raised.
    """
    attempt = 0
    while True:
        attempt += 1
        code, error = _attempt(start)
        if _gives_up(code, error, attempt) or not _pause(attempt, label, log, sleep):
            return _settle(code, error)
