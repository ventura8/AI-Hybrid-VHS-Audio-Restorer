"""Out of memory told as out of memory, never as a broken install or a corrupt model.

Two messages misled a user whose machine ran out of memory: a dependency probe whose import
failed for lack of memory read "CRITICAL: Missing: Audio-Separator" / "Dependencies Missing",
and audio-separator, whose model load failed on an allocation, said the model file "is corrupt
or incomplete" and should be deleted. Both now name the memory failure and raise `MemoryError`,
which `memory_guard.is_out_of_memory` recognises, so a batch child fails the file and the
parent restores it again alone (`restore_audio_hybrid._retry_alone`).
"""

import subprocess
import urllib.error

from . import process_start

# Windows' ERROR_COMMITMENT_LIMIT: "The paging file is too small for this operation to complete."
WINERROR_PAGING_FILE = 1455
# How an allocation failure reads in a message or a child's stderr.
_MARKERS = ("defaultcpuallocator: not enough memory", "unable to allocate", "paging file is too small", "memoryerror")
_CHAIN_LIMIT = 8
# A download or network failure: the file may be fine, so the load runs once more without deleting it.
_TRANSIENT_TYPES = (ConnectionError, TimeoutError, urllib.error.URLError)
_TRANSIENT_MODULES = ("requests", "urllib3", "http.client", "socket")


def _chain(exc):
    """The exception, then its causes and contexts, at most `_CHAIN_LIMIT` deep."""
    for _ in range(_CHAIN_LIMIT):
        if exc is None:
            return
        yield exc
        exc = exc.__cause__ or exc.__context__


def text_is_allocation_failure(text):
    """Whether a message or a child's output reports an allocation failure."""
    lowered = (text or "").lower()
    return any(marker in lowered for marker in _MARKERS)


def _single_is_allocation_failure(exc):
    if isinstance(exc, MemoryError) or getattr(exc, "winerror", None) == WINERROR_PAGING_FILE:
        return True
    return text_is_allocation_failure(str(exc))


def is_allocation_failure(exc):
    """Whether `exc` or anything in its cause chain is an allocation the host refused."""
    return any(_single_is_allocation_failure(link) for link in _chain(exc))


def probe_succeeds(name, command, log):
    """Runs a dependency probe; True when it exits 0, False when the tool is missing.

    A probe whose output reports an allocation failure is not a missing tool: it is logged as out
    of memory and raised as `MemoryError`.
    """
    return successful_probe(name, command, log) is not None


def successful_probe(name, command, log, *, stdout=subprocess.DEVNULL, timeout=10):
    """Return the successful process or None, preserving startup and allocation failures."""
    result = _run_probe(name, command, log, stdout, timeout)
    if result is None or result.returncode == 0:
        return result
    stderr = (result.stderr or b"").decode("utf-8", "replace")
    if text_is_allocation_failure(stderr):
        raise _out_of_memory(name, log)
    return None


def _run_probe(name, command, log, stdout, timeout):
    """The probe's completed process, or None when it could not start for a reason other than memory."""
    result = None

    def start():
        nonlocal result
        result = subprocess.run(command, stdout=stdout, stderr=subprocess.PIPE, check=False, timeout=timeout)
        return result.returncode

    try:
        code = process_start.retrying(start, name, log=log)
    except (OSError, subprocess.SubprocessError) as exc:
        if process_start.is_start_failure(exc):
            raise DependencyStartFailure(f"{name} could not start after retries") from exc
        if is_allocation_failure(exc):
            raise _out_of_memory(name, log) from exc
        return None
    if process_start.is_start_failure_code(code):
        raise DependencyStartFailure(f"{name} could not start after retries (0x{code & 0xFFFFFFFF:08X})")
    return result


class DependencyStartFailure(MemoryError):
    """A dependency could not start even after the bounded commit waits."""


def _out_of_memory(name, log):
    log(f"CRITICAL: Out of memory while loading {name}: it is installed, the machine ran out of RAM.", is_error=True)
    return MemoryError(f"out of memory while loading {name}")


def reraise_model_load_failure(exc, model_name, log):
    """Raises `MemoryError` from `exc` when the model load failed on an allocation; returns otherwise."""
    if not is_allocation_failure(exc):
        return
    log(
        f"    [Error] Loading model '{model_name}' ran out of memory. The model file is fine: do not delete it, "
        "whatever audio-separator says about a corrupt or incomplete file.",
        is_error=True,
    )
    raise MemoryError(f"out of memory while loading model {model_name}") from exc


def _load_reporting_oom(load, model_name, log):
    try:
        load()
    except Exception as exc:
        reraise_model_load_failure(exc, model_name, log)
        raise


def load_model_or_purge(load, model_name, purge, log):
    """Runs `load`; a failure other than memory loads once more when `purge` returns True (it deleted a corrupt
    file, or the file has no published checksum to judge it by) or the failure was a download or network error.

    An allocation failure, first time or on the retry, raises `MemoryError` and never purges; a failure on a
    file `purge` keeps (it returns False) raises as it came.
    """
    try:
        _load_reporting_oom(load, model_name, log)
    except MemoryError:
        raise
    except Exception as exc:  # audio-separator raises anything from a bad checkpoint
        log(f"    [Warning] Initial model load failed ({exc}). Checking the local file...", is_error=True)
        if not purge(model_name) and not is_transient_failure(exc):
            raise
        _load_reporting_oom(load, model_name, log)


def _is_transient(exc):
    return isinstance(exc, _TRANSIENT_TYPES) or type(exc).__module__.split(".")[0] in _TRANSIENT_MODULES


def is_transient_failure(exc):
    """Whether `exc` or anything in its cause chain is a download or network failure (worth one more try)."""
    return any(_is_transient(item) for item in _chain(exc))
