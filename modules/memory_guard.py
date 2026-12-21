"""Failures that end the file instead of skipping a stage: out of memory or a vanished work file, in every run.

A stage that fails is skipped and the restoration goes on. These failures are not the tape's own
and must never ship an output that differs from a run with the memory and the files it needed:

- out of memory, in every run (v1.5.2). On 2026-11-29 eight neural jobs on a 61.6 GB host failed
  six tapes and shipped a seventh without its plosive tamer; in the v1.5.2 campaign a solo run's
  sibilant guard hit numpy's "Unable to allocate 8.00 MiB", logged "Skipped after failure", and the
  degraded file was saved and scored as clean. The file fails instead: a batch parent restores it
  again (side by side, then alone, `restore_audio_hybrid`), and a single-file run exits 1.
- a file of the job's own work directory (`.temp_work_<stem>`) gone mid-run, in every run: the
  directory was removed under the job. On 2026-11-29 a batch stopped by hand and its work folders
  cleaned while two orphaned jobs ran on: both skipped the hiss gate, the reference suppressor and
  the pause floor, synced nothing ("Using unaligned"), and reported "Task Completed".

- a stage that must never be skipped ran out of memory (`UnrecoverableOutOfMemory`), in every run:
  cathar's SPADE declip on a long tape (about 28 GB per hour) skipped on a solo run would ship the
  tape without its declip and say nothing.

- a command Windows could not start for want of commit (0xC0000142, `process_start`), in every
  run: the condition is transient, and a stage skipped for it would ship a tape that a rerun a
  minute later restores whole. `process_start.retrying` waits and retries first; one that outlasts
  that fails the file, and the app exits `process_start.EXIT_RESOURCE`.

Every stage that skips on failure calls `reraise_unrecoverable(exc)` first.
A subprocess allocation failure is read from its stderr as well as its
stdout; a command argument or path that merely contains those words is
stripped first, so a tape named "Out of Memory" is not treated as one.
"""

import ast
import os
import re
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from itertools import islice
from pathlib import Path

from . import oom_report, process_start

BATCH_CHILD_ENV = "AI_RESTORE_BATCH_CHILD"
WORK_DIR_MARKER = ".temp_work_"
# `hygiene.PARTIAL_MARKER`, the mark of a stage's partial (hygiene imports utils, which imports this module).
PARTIAL_MARKER = ".tmp"

# How the allocators say it: numpy ("Unable to allocate"), torch on the CPU ("DefaultCPUAllocator:
# not enough memory") and on CUDA ("CUDA out of memory"), Rust's cathar ("memory allocation of N
# bytes failed"), the CUDA runtime's error name, and Windows' error 1455 ("The paging file is too small",
# the whole-file declip of a 71 min tape past 26 GB).
_MARKERS = (
    "paging file is too small",
    "out of memory",
    "not enough memory",
    "cannot allocate memory",
    "unable to allocate",
    "memory allocation of",
    "cudaerrormemoryallocation",
)
# The work directory of the file this interpreter is restoring (`guarding`), or None between files.
_work_dir = None


class VanishedWorkFile(RuntimeError):
    """A child detected a missing work file while the job's directory still existed."""


class UnrecoverableOutOfMemory(MemoryError):
    """An out-of-memory failure of a stage that must fail the file on every run, never be skipped. Its message starts
    with `UNRECOVERABLE_MARKER`, so a parent that only sees a child's output (a two-pass preset render) passes it on."""


UNRECOVERABLE_MARKER = "Unrecoverable out of memory:"


def _chain(exc):
    """The exception and its causes, including implicit context."""
    return process_start.exception_chain(exc, include_context=True)


def has_unrecoverable_marker(text):
    """Match an explicit unrecoverable marker outside libsndfile's quoted path."""
    return UNRECOVERABLE_MARKER in _diagnostic(text)


def _caused_by(exc, kind):
    """Whether a failure of this kind survived in the exception chain."""
    return any(isinstance(link, kind) for link in _chain(exc))


def is_unrecoverable_out_of_memory(exc):
    """Whether the failure, or one it was raised from or whose output it carries, is an `UnrecoverableOutOfMemory`."""
    if _caused_by(exc, UnrecoverableOutOfMemory):
        return True
    return any(has_unrecoverable_marker(text) for text in _texts(exc))


def _text(value):
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value or "")


def _allocation_message(text):
    lowered = text.lower()
    return any(marker in lowered for marker in _MARKERS)


def _strip_arg(text, arg):
    text = text.replace(f"{arg}:", "").replace(f"'{arg}'", "").replace(f'"{arg}"', "")
    return text if arg.lower() in _MARKERS else text.replace(arg, "")


def _allocation_args(command):
    """Command arguments whose own text matches an allocator marker."""
    if not isinstance(command, (list, tuple)):
        return ()
    return tuple(str(arg) for arg in command if _allocation_message(str(arg)))


def _diagnostic(stderr, command=None, known_paths=()):
    """Keep the error without libsndfile's quoted path or an echoed input name: a tape can be named 'Out of Memory'."""
    paths = tuple(filter(None, (*known_paths, *_allocation_args(command), _work_dir)))
    text = oom_report.diagnostic_text(_text(stderr), paths)
    if not text or not isinstance(command, (list, tuple)):
        return text
    for arg in filter(_allocation_message, map(str, command)):
        text = _strip_arg(text, arg)
    return text


def checked_stdout(result):
    """Reject allocation diagnostics even on exit zero, before consuming possibly partial binary stdout."""
    diagnostic = _diagnostic(result.stderr, result.args)
    if _allocation_message(diagnostic):
        raise UnrecoverableOutOfMemory(f"{UNRECOVERABLE_MARKER} {diagnostic.strip()}")
    return result.stdout


def _path_parent(path):
    text = str(path)
    separator = max(text.rfind("/"), text.rfind("\\"))
    return text[:separator] if separator > 0 else ""


def _is_path_parent(parent):
    return WORK_DIR_MARKER in parent or parent.startswith(("/", "\\\\")) or (len(parent) > 2 and parent[1] == ":" and parent[2] in "/\\")


def _diagnostic_paths(exc):
    path = getattr(exc, "path", None)
    if not path:
        return tuple(filter(None, (_work_dir,)))
    parent = _path_parent(path)
    if not _is_path_parent(parent):
        parent = None
    return tuple(filter(None, (_work_dir, path, parent)))


def _texts(exc, limit=None, message=None):
    """The exception's message and a subprocess's captured output and stderr, then its cause's."""
    for link in islice(oom_report.exception_chain(exc), limit):
        yield from _link_texts(link, message)


def _link_texts(link, message):
    """One chain link's diagnostic texts: raw when `message` extracts paths, scrubbed otherwise."""
    output = _text(getattr(link, "output", None))
    if message is not None:
        yield message(link)
        yield output
        yield _text(getattr(link, "stderr", None))
        return
    known_paths = _diagnostic_paths(link)
    command = getattr(link, "cmd", None)
    yield oom_report.diagnostic_message(link, known_paths)
    yield _diagnostic(output, command, known_paths)
    yield _diagnostic(getattr(link, "stderr", None), command, known_paths)


def _allocation_error(exc):
    return (
        isinstance(exc, BrokenProcessPool)
        or type(exc).__name__ == "OutOfMemoryError"
        or oom_report.is_host_allocation_error(exc, _diagnostic_paths(exc))
    )


def is_out_of_memory(exc):
    """Whether the failure is an allocation the host or the GPU refused. A broken process pool counts: its worker
    was killed, on a batch machine by the memory it ran out of, and the pool names no cause."""
    if any(_allocation_error(link) for link in oom_report.exception_chain(exc)):
        return True
    return _reports_allocation_failure(exc)


def _reports_allocation_failure(exc):
    if any(_link_has_memory_traceback(link) for link in _chain(exc)):
        return True
    return any(has_allocation_message(text) for text in _texts(exc))


def _link_has_memory_traceback(link):
    """A child can end with a bare MemoryError on stdout or stderr."""
    return has_memory_traceback(getattr(link, "output", None)) or has_memory_traceback(getattr(link, "stderr", None))


def has_allocation_message(text):
    """Match the same allocator diagnostics in exceptions and in a child's output before its tail is trimmed."""
    return _allocation_message(_diagnostic(text))


def has_memory_traceback(output):
    """A child can end with a bare MemoryError. A path containing that word is not a traceback."""
    if isinstance(output, bytes):
        output = output.decode("utf-8", "replace")
    return isinstance(output, str) and bool(re.search(r"(?m)^MemoryError(?:[ \t\r]*$|:)", output))


def _literal(text):
    """A repr-quoted path decoded, or None when it does not parse."""
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return None


def _named_paths(exc):
    """The paths the failure names: a FileNotFoundError's, and every file libsndfile could not open."""
    for link in _chain(exc):
        if getattr(link, "filename", None):
            yield link.filename
        yield from _opened_paths(link)


def _opened_paths(link):
    """Extract libsndfile paths from this wrapper and its captured streams."""
    for text in _link_texts(link, str):
        for match in oom_report.OPEN_FAILURE.finditer(text):
            name = _literal(match.group("lit"))
            if name:
                yield name


@contextmanager
def guarding(work_dir):
    """Names `work_dir` as the restoration's own while it runs: a failure once it is gone ends the file."""
    global _work_dir
    previous, _work_dir = _work_dir, Path(work_dir)
    try:
        yield
    finally:
        _work_dir = previous


def is_vanished_work_file(exc, inputs=()):
    """Whether the restoration's own work directory is gone, or a work file the failure names or the stage read is.

    The directory check covers a failure whose message names no file (a subprocess's exit status, say);
    `inputs`, the files the failed step read, cover one file of a work directory that is still there.
    """
    if _work_dir is not None and not _work_dir.exists():
        return True
    if _caused_by(exc, VanishedWorkFile):
        return True
    return any(_vanished(name) for name in [*_named_paths(exc), *inputs])


def _is_partial(path):
    """Mirror `hygiene.is_partial` without importing `hygiene` (which imports `utils`, which imports this module)."""
    name = path.name
    if f"{PARTIAL_MARKER}." in name or name.endswith(PARTIAL_MARKER):
        return True
    # audio-separator publishes through mkstemp(prefix=".<name>.", suffix=".wav", dir=<output>).
    return name.startswith(".") and name.endswith(".wav")


def _vanished(name):
    """Whether a named work file is gone. An unpublished partial is removed by its own cleanup when a stage
    fails, so its absence says the work directory is gone only with its folder."""
    path = Path(os.fsdecode(name))
    if WORK_DIR_MARKER not in str(path):
        return False
    if _is_partial(path):
        return not path.parent.exists()
    return not path.exists()


def reraise_unrecoverable(exc, inputs=()):
    """Re-raises `exc` when the file must fail rather than skip the stage; returns otherwise.

    `inputs` names the files the failed step read: one of the job's own work files gone among them ends
    the file even when the failure (a subprocess's exit status) names none.
    """
    if _must_fail(exc, inputs):
        raise exc


def note_start_failure(exc):
    """Record a start failure whether it reached a stage guard or went straight to the file handler."""
    if process_start.is_start_failure(exc):
        process_start.note()
        return True
    return False


def _must_fail(exc, inputs):
    """Whether `exc` fails the file: see `reraise_unrecoverable`."""
    return note_start_failure(exc) or is_out_of_memory(exc) or is_unrecoverable_out_of_memory(exc) or is_vanished_work_file(exc, inputs)
