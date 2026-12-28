"""Out of memory told as out of memory, never as a broken install or a corrupt model.

Two messages misled a user whose machine ran out of memory: a dependency probe whose import
failed for lack of memory read "CRITICAL: Missing: Audio-Separator" / "Dependencies Missing",
and audio-separator, whose model load failed on an allocation, said the model file "is corrupt
or incomplete" and should be deleted. Both now name the memory failure and raise `MemoryError`,
which `memory_guard.is_out_of_memory` recognises, so a batch child fails the file and the
parent restores it again alone (`restore_audio_hybrid._retry_alone`).
"""

import errno
import re
import subprocess
import urllib.error
from itertools import islice

from . import process_start

# Windows ERROR_NOT_ENOUGH_MEMORY, ERROR_OUTOFMEMORY and ERROR_COMMITMENT_LIMIT.
_HOST_WINERRORS = (8, 14, 1455)
# How an allocation failure reads in a message or a child's stderr.
_MARKERS = (
    "unable to allocate",
    "cannot allocate memory",
    "internal malloc () failed",
    "paging file is too small",
)
# A traceback line or a loader's embedded diagnostic can name the exception. A filename can contain the same word.
_MEMORY_ERROR_NAMES = ("memoryerror", "outofmemoryerror", "torch.outofmemoryerror", "torch.cuda.outofmemoryerror")
# libsndfile quotes the path before its diagnostic ("Error opening '...': Internal malloc () failed.").
OPEN_FAILURE = re.compile(r"""Error opening (?P<lit>'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")""")
# Path-bearing wrapper templates in two_pass_presets and audio-separator.
_WRAPPER_PATH = re.compile(
    r"(?<=preset render in ).+?(?= (?:timed out|failed:|recorded no output))"
    r"|(?<=Audio file ).+?(?= contains (?:no audio frames|non-finite samples))"
)
_PATH_MARK = "<path>"
_QUOTED_TEXT = re.compile(r"""'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*\"""")
_ABS_PATH_PREFIX = re.compile(r"^(?:[A-Za-z]:[/\\]|\\\\|/)")
_PATH_BOUNDARY = r"(?=$|[/\\\s:;,)\].!?'\"])"
# A RoFormer error can combine two loaders' diagnostics. A CPU mention alone is not an allocation failure.
_HOST_OOM = re.compile(
    r"\b(?:defaultcpuallocator|cpu|host):?\s+(?:out of memory|not enough memory)\b|\bout of memory on (?:the )?(?:cpu|host)\b"
)
# Match only the allocation that names the GPU. Another allocation in the same message may be NumPy's.
_GPU_ALLOCATIONS = (
    re.compile(r"\b(?:cannot|unable to) allocate memory on (?:the )?(?:gpu|cuda)\b"),
    re.compile(r"\bunable to allocate (?:\d[\d.]* *(?:bytes?|[kmgt]?i?b) )?on (?:the )?(?:gpu|cuda)\b"),
)
_CUDA_MARKERS = (
    "cuda out of memory",
    "cuda error: out of memory",
    "cuda driver error: out of memory",
    "cuda: out of memory",
    "cudaerrormemoryallocation",
)
# A download or network failure: the file may be fine, so the load runs once more without deleting it.
_TRANSIENT_TYPES = (ConnectionError, TimeoutError, urllib.error.URLError)
_TRANSIENT_MODULES = ("requests", "urllib3", "http.client", "socket")
_TRANSIENT_CHAIN_LIMIT = 8


def exception_chain(exc):
    """Follow explicit causes, otherwise implicit contexts, stopping at the first repeated object."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ if exc.__cause__ is not None else exc.__context__


def _names_memory_error(message):
    """Whether a line of `message`, or a part of it after ": ", starts with the name of a memory error."""
    return any(_starts_with_memory_error(part) for line in message.split("\n") for part in _error_parts(line))


def _error_parts(line):
    """`line` and what follows each ": " in it."""
    pieces = line.split(": ")
    return [": ".join(pieces[index:]) for index in range(len(pieces))]


def _starts_with_memory_error(text):
    """Whether `text` starts with a memory error's name that ends there: at the line's end, a ":" or a "; "."""
    text = text.lstrip(" \t")
    rests = [text.removeprefix(name) for name in _MEMORY_ERROR_NAMES if text.startswith(name)]
    return any(rest.startswith((":", "; ")) or not rest.strip(" \t\r") for rest in rests)


def text_is_allocation_failure(text):
    """Whether a message or a child's output reports an allocation failure."""
    lowered = (text or "").lower()
    return any(marker in lowered for marker in _MARKERS) or _HOST_OOM.search(lowered) is not None or _names_memory_error(lowered)


def _os_error_message(exc):
    return str(exc.strerror or "")


def _replace_quoted_path(match):
    inner = match.group(0)[1:-1]
    if ".temp_work_" in inner or _ABS_PATH_PREFIX.match(inner):
        return _PATH_MARK
    return match.group(0)


def _known_path_spellings(path):
    value = str(path)
    return {value, value.replace("\\", "/"), value.replace("/", "\\")}


def _scrub_known_paths(text, known_paths):
    spellings = {spelling for path in known_paths if path for spelling in _known_path_spellings(path)}
    for spelling in sorted(spellings, key=len, reverse=True):
        text = re.sub(re.escape(spelling) + _PATH_BOUNDARY, _PATH_MARK, text, flags=re.IGNORECASE)
    return text


def diagnostic_text(text, known_paths=()):
    """Scrub bounded path forms and exact paths supplied by the caller, never guessed free text."""
    cleaned = _scrub_known_paths(str(text), known_paths)
    cleaned = OPEN_FAILURE.sub("Error opening <path>", cleaned)
    cleaned = _WRAPPER_PATH.sub(_PATH_MARK, cleaned)
    cleaned = _QUOTED_TEXT.sub(_replace_quoted_path, cleaned)
    return cleaned


def _is_export_wrapper(exc):
    """audio-separator's AudioExportError wraps its cause and formats both target_path and str(cause)."""
    cause = exc.__cause__ if exc.__cause__ is not None else exc.__context__
    return cause is not None and getattr(exc, "path", None) is not None and getattr(exc, "backend", None) is not None


def _wrapped_message(exc):
    if isinstance(exc, OSError) and exc.filename is not None:
        return _os_error_message(exc)
    if isinstance(exc, subprocess.SubprocessError) or _is_export_wrapper(exc):
        return ""
    return None


def _subprocess_cause_message(exc):
    cause = exc.__cause__ if exc.__cause__ is not None else exc.__context__
    return str(cause) if isinstance(cause, subprocess.SubprocessError) else ""


def diagnostic_message(exc, known_paths=()):
    """Keep OS paths, command lines, and wrapped path literals out of allocator diagnostics."""
    wrapped = _wrapped_message(exc)
    if wrapped is not None:
        return wrapped
    text = str(exc)
    subprocess_message = _subprocess_cause_message(exc)
    if subprocess_message:
        text = text.replace(subprocess_message, "<command>")
    path = getattr(exc, "path", None)
    if path:
        known_paths = (*known_paths, path)
    return diagnostic_text(text, known_paths)


def _without_gpu_allocations(message):
    """`message` without the allocations that name the GPU."""
    for allocation in _GPU_ALLOCATIONS:
        message = allocation.sub("", message)
    return message


def is_host_allocation_error(exc, known_paths=()):
    """Recognize a single host allocation error even when the OS message is localized."""
    if isinstance(exc, MemoryError) or getattr(exc, "winerror", None) in _HOST_WINERRORS:
        return True
    if getattr(exc, "errno", None) == errno.ENOMEM:
        return True
    message = diagnostic_message(exc, known_paths).lower()
    if _cuda_message(message):
        # A stringified torch.OutOfMemoryError can describe this same CUDA failure.
        message = _without_gpu_allocations(message.replace("outofmemoryerror", ""))
    return text_is_allocation_failure(message)


def is_allocation_failure(exc):
    """Whether `exc` or anything in its cause chain is an allocation the host refused."""
    return any(is_host_allocation_error(link) for link in exception_chain(exc))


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


def is_cuda_oom(exc):
    """Require a CUDA allocation diagnostic in one message. A host allocation failure takes precedence."""
    if is_allocation_failure(exc):
        return False
    return any(_cuda_message(diagnostic_message(link).lower()) for link in exception_chain(exc))


def _cuda_message(message):
    return any(marker in message for marker in _CUDA_MARKERS)


def _load_reporting_oom(load, model_name, log):
    try:
        load()
    except Exception as exc:
        if is_cuda_oom(exc):
            raise
        reraise_model_load_failure(exc, model_name, log)
        raise


def load_model_or_purge(load, model_name, purge, log):
    """Runs `load`; a failure other than memory loads once more when `purge` returns True (it deleted a corrupt
    file, or the file has no published checksum to judge it by) or the failure was a download or network error.

    A host allocation failure raises `MemoryError`. A CUDA allocation failure propagates to the cold-load
    retry outside the model lock. Neither failure purges the checkpoint.
    """
    try:
        _load_reporting_oom(load, model_name, log)
    except MemoryError:
        raise
    except Exception as exc:  # audio-separator raises anything from a bad checkpoint
        if is_cuda_oom(exc):
            raise
        log(f"    [Warning] Initial model load failed ({exc}). Checking the local file...", is_error=True)
        if not _retry_checkpoint(purge, model_name, exc):
            raise
        _load_reporting_oom(load, model_name, log)


def _retry_checkpoint(purge, model_name, exc):
    return purge(model_name) or is_transient_failure(exc)


def _is_transient(exc):
    return isinstance(exc, _TRANSIENT_TYPES) or type(exc).__module__.split(".")[0] in _TRANSIENT_MODULES


def is_transient_failure(exc):
    """Keep the original eight-link search for a download or network failure worth one more try."""
    return any(_is_transient(item) for item in islice(exception_chain(exc), _TRANSIENT_CHAIN_LIMIT))
