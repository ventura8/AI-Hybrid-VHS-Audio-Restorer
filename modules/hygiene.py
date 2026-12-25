"""Temp and file hygiene shared by every stage.

Every stage writes through a same-directory partial and publishes it with one rename: a
power cut or a kill part-way through leaves a partial, never a target that reads as a
finished file. A WAV truncated mid-stream keeps a valid header, so the validity check
that lets a rerun resume would otherwise take the fragment for the whole.

While a video is processed, every temp-file API is pointed inside its work directory so
library scratch leaves with the work directory rather than accumulating in the system
temp.

The work directory sits beside the tape, a path a folder of tapes can plant: shipped as a
link (`.temp_work_<stem>` pointing at the user's home), the partial sweep walked the tree it
points to and unlinked every `*.tmp*` and hidden `*.wav` there, and the stages wrote into
it (security review, 2026-10-26). `open_work_dir` refuses a link or a non-directory at the
path, the sweep never follows a link, and a stale partial that is a dangling link is
removed rather than written through. A real work directory can carry links too: one named
like a partial (`original.tmp.wav` pointing at a file the user owns) was skipped by the sweep
and the extraction's `ffmpeg -y` wrote through it (security review of PR #21, 2026-10-29).
The app makes no links, so the sweep removes every link it meets inside the work directory,
the link itself and never what it points to, and a stage that writes its partial with ffmpeg
removes a stale one first (`remove_stale`).
"""

import contextlib
import filecmp
import gc
import itertools
import os
import secrets
import shutil
import tempfile
import time
from pathlib import Path

import psutil

from .utils import log_msg

PARTIAL_MARKER = ".tmp"
# The AI ear's disk-backed scratch (modules/ear/judge.py, Scratch): memmaps a Windows process may still hold.
JUDGE_SCRATCH_PREFIX = ".judge_scratch_"
_TEMP_ENV_KEYS = ("TMPDIR", "TEMP", "TMP")


def partial_path(target, unique=False):
    """The same-directory partial a stage writes before publishing `target`.

    `unique` adds the process id and a random suffix, so two processes writing the same target (two ear runs filling
    one cache) never share a partial; the name keeps the marker, so the sweep still finds it.
    """
    target = Path(target)
    tag = f".{os.getpid()}-{secrets.token_hex(4)}" if unique else ""
    return target.with_name(f"{target.stem}{PARTIAL_MARKER}{tag}{target.suffix}")


class WorkDirRefused(OSError):
    """A work directory's path holds a link or something other than a directory this run can own."""


def is_link(path):
    """Whether `path` is a symbolic link or a Windows directory junction: either leads out of the tree it sits in."""
    path = Path(path)
    return path.is_symlink() or path.is_junction()


def open_work_dir(work_dir):
    """Creates `work_dir`, or reopens one an earlier run left, and returns it; raises `WorkDirRefused` when the path is
    a link or not a directory, before and after the mkdir, so nothing is swept or written inside a tree it leads to."""
    work_dir = Path(work_dir)
    if is_link(work_dir):
        raise WorkDirRefused(f"{work_dir.name} is a link; nothing is written inside the tree it points to")
    work_dir.mkdir(exist_ok=True)
    if is_link(work_dir) or not work_dir.is_dir():
        raise WorkDirRefused(f"{work_dir.name} is not a directory this run can own")
    return work_dir


def remove_stale(path):
    """Removes `path`, a link included and a dangling one too: the next write would otherwise go through it."""
    path = Path(path)
    if is_link(path):
        _remove_link(path)
    elif path.exists():
        path.unlink()


def _remove_link(path):
    """Removes a link entry itself, never what it points to: a file link by unlink, a directory link or a junction by
    rmdir where the platform refuses to unlink one (Windows)."""
    try:
        path.unlink()
    except (IsADirectoryError, PermissionError):
        os.rmdir(path)


def _finish_partial(partial, target, completed, unique=False):
    """Publishes a completed partial that was written; removes the partial of a failed stage."""
    if not completed:
        remove_stale(partial)
    elif partial.exists():
        (publish_shared if unique else publish)(partial, target)


def _same_content(first, second):
    """Whether two files hold the same bytes (False when either cannot be read)."""
    try:
        return filecmp.cmp(str(first), str(second), shallow=False)
    except OSError:
        return False


def publish_shared(partial, target):
    """`publish` for a target other processes may write at the same time with the same content (a cache entry).

    A losing `os.replace` (Windows refuses one while another writer's replace holds the target) is harmless when the
    target already holds the same bytes: the partial is dropped and the target kept. Any other failure is raised.
    """
    try:
        publish(partial, target)
    except OSError:
        if not _same_content(partial, target):
            raise
        remove_stale(partial)


@contextlib.contextmanager
def atomic_target(target, unique=False):
    """Yields the partial to write; publishes it over `target` on success, removes it otherwise.

    A stage that writes nothing (it returned before opening the partial) publishes nothing. `unique` gives the
    partial a per-process name and publishes through `publish_shared`, for targets concurrent processes share.
    """
    target = Path(target)
    partial = partial_path(target, unique)
    remove_stale(partial)
    completed = False
    try:
        yield partial
        completed = True
    finally:
        _finish_partial(partial, target, completed, unique)


# Directory entries are made durable on POSIX by syncing the directory; Windows cannot open
# a directory for that, and its rename is journalled by the filesystem.
SYNC_DIRECTORIES = os.name == "posix"


def _fsync(path, flags):
    """Flushes a file or directory to stable storage."""
    descriptor = os.open(str(path), flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish(partial, target):
    """Replaces `target` with `partial` in one step, durably.

    The rename alone makes the file visible; it does not make its bytes durable. After a
    power loss a file renamed into place can come back truncated, and a truncated WAV
    still reads as valid audio, which is the failure this module exists to prevent. The
    partial is flushed to storage before the rename, and on POSIX its directory after it,
    so the new entry is durable too.
    """
    partial, target = Path(partial), Path(target)
    _fsync(partial, os.O_RDWR)
    os.replace(str(partial), str(target))
    if SYNC_DIRECTORIES:
        _fsync(target.parent, os.O_RDONLY)


def is_partial(path):
    """Whether a file is an unpublished partial: ours, or a same-directory temp a library left."""
    name = path.name
    if f"{PARTIAL_MARKER}." in name or name.endswith(PARTIAL_MARKER):
        return True
    # audio-separator publishes through mkstemp(prefix=".<name>.", suffix=".wav", dir=<output>).
    return name.startswith(".") and name.endswith(".wav")


def _remove_swept(path, removed, remove, what):
    try:
        remove(path)
        removed.append(path)
    except OSError as exc:
        log_msg(f"    [Hygiene] Could not remove {what} {path.name}: {exc}", is_error=True)


def _real_dirs(root, names):
    """The subdirectory names under `root` that are not links, so a walk stays inside the tree."""
    return [name for name in names if not is_link(Path(root) / name)]


def _swept_under(work_dir):
    """`(partials, links)` below a directory, walked without following a link: every unpublished partial that is a
    real file, and every link, whatever its name; nothing when the directory does not exist or is itself a link."""
    if is_link(work_dir) or not work_dir.is_dir():
        return [], []
    partials, links = [], []
    for root, dirs, files in os.walk(work_dir, followlinks=False):
        links += _links_among(root, dirs + files)
        dirs[:] = _real_dirs(root, dirs)
        partials += _partial_files(root, files)
    return partials, links


def _links_among(root, names):
    """The entries under `root` that are links: the app makes none, so each was planted."""
    return [path for path in (Path(root) / name for name in names) if is_link(path)]


def _partial_files(root, names):
    """The files under `root` named as partials, links left out (the sweep removes those as links)."""
    paths = [Path(root) / name for name in names]
    return [path for path in paths if is_partial(path) and not is_link(path)]


def sweep_partials(work_dir):
    """Removes every unpublished partial and every link under a work directory; returns the paths removed.

    Run when a work directory is (re)opened, so a resumed restoration never globs a
    fragment from the interrupted run as a finished stage output, and no stage writes
    through a link a folder of tapes planted inside it. A link is removed, never followed.
    """
    removed = []
    partials, links = _swept_under(Path(work_dir))
    for path in partials:
        _remove_swept(path, removed, Path.unlink, "partial")
    for path in links:
        _remove_swept(path, removed, _remove_link, "link")
    if removed:
        log_msg(f"  [Hygiene] Removed {len(removed)} unfinished partial file(s) or link(s) from the previous run.")
    sweep_judge_scratch(work_dir)
    return removed


def judge_scratch_dirs(root):
    """Every `.judge_scratch_*` folder under `root` that is a real directory, walked without following a link and
    without descending into a scratch folder."""
    if is_link(root) or not Path(root).is_dir():
        return []
    found = []
    for here, dirs, _files in os.walk(root, followlinks=False):
        found += _split_scratch(here, dirs)
    return found


def _split_scratch(here, dirs):
    """The judge scratch folders among `dirs`; `dirs` is left holding the real, non-scratch ones to descend into."""
    real = _real_dirs(here, dirs)
    scratch = list(filter(_is_judge_scratch, real))
    dirs[:] = list(itertools.filterfalse(_is_judge_scratch, real))
    return [Path(here) / name for name in scratch]


def _is_judge_scratch(name):
    """Whether a directory name is a judge scratch folder's."""
    return name.startswith(JUDGE_SCRATCH_PREFIX)


def _process_start():
    """This process's start time, seconds since the epoch (a folder modified before it is no live judge's here)."""
    return psutil.Process().create_time()


def sweep_judge_scratch(work_dir):
    """Removes the AI ear's scratch folders an earlier process left under `work_dir` (a still-mapped memmap made its
    delete fail on Windows); returns the folders removed. A folder modified since this process started may be a live
    judge's and is left alone; one that stays locked is kept with a WARNING."""
    started = _process_start()
    removed = []
    for folder in judge_scratch_dirs(work_dir):
        if _modified_before(folder, started) and remove_scratch(folder):
            removed.append(folder)
    if removed:
        log_msg(f"  [Hygiene] Removed {len(removed)} leftover judge scratch folder(s) from an earlier run.")
    return removed


def _modified_before(folder, started):
    """Whether `folder` was last modified before `started` (False when it has gone meanwhile)."""
    try:
        return folder.stat().st_mtime < started
    except OSError:
        return False


def remove_scratch(folder, attempts=5, delay_s=0.2):
    """Removes a judge scratch folder once the garbage collector has released its memmaps, retrying briefly for the
    handles Windows releases late; logs a WARNING and returns False when it stays."""
    gc.collect()
    if remove_tree(folder, attempts=attempts, delay_s=delay_s):
        return True
    log_msg(
        f"    [Warning] Could not remove the judge scratch folder {folder}; it is removed when the work directory is reopened.",
        level="WARNING",
    )
    return False


def _restore_env(saved_env):
    for key, value in saved_env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


@contextlib.contextmanager
def scoped_temp_dir(work_dir):
    """Points every temp-file API at a folder inside the work directory for the block.

    Python's `tempfile`, and any child process (ffmpeg, resemble-enhance, cathar) through
    the TMP/TEMP/TMPDIR variables it inherits.
    """
    scratch = Path(work_dir) / "tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    saved_env = {key: os.environ.get(key) for key in _TEMP_ENV_KEYS}
    saved_tempdir = tempfile.tempdir
    for key in _TEMP_ENV_KEYS:
        os.environ[key] = str(scratch)
    tempfile.tempdir = str(scratch)
    try:
        yield scratch
    finally:
        tempfile.tempdir = saved_tempdir
        _restore_env(saved_env)


def remove_tree(path, attempts=3, delay_s=0.5):
    """Removes a directory tree, retrying briefly for handles Windows releases late; returns True when gone."""
    path = Path(path)
    for attempt in range(attempts):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except OSError:
            pass
        if not path.exists():
            return True
        if attempt < attempts - 1:
            time.sleep(delay_s)
    return not path.exists()


def remove_own_tree(path):
    """`remove_tree` on a folder this app made: a link is refused, and a folder that stays only logs a WARNING."""
    path = Path(path)
    if is_link(path):
        log_msg(f"    [Hygiene] WARNING: {path.name} is a link; it is not removed.", level="WARNING")
        return False
    if remove_tree(path):
        return True
    log_msg(f"    [Hygiene] WARNING: could not remove {path.name}; it goes with the work folder.", level="WARNING")
    return False


def remove_children(folder):
    """`remove_own_tree` on every entry of `folder`; nothing when it is missing or itself a link."""
    folder = Path(folder)
    if is_link(folder) or not folder.is_dir():
        return
    for child in sorted(folder.iterdir()):
        remove_own_tree(child)
