#!/usr/bin/env python3
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from modules import (
    batch_free_memory,
    batch_jobs,
    batch_parent,
    better_stack,
    ear_listener,
    exit_pause,
    process_start,
    run_report,
    run_status,
    separator_cache,
)
from modules.config import APP_DIR, BATCH_JOBS, EAR_LISTENER, PROCESS_MODE, TWO_PASS_ENABLE
from modules.memory_guard import BATCH_CHILD_ENV
from modules.oom_report import DependencyStartFailure
from modules.ui import _get_input_files, _show_banner, run_init_sequence
from modules.utils import check_dependencies, log_msg, one_line, open_private_log, stop_for_lost_parent

# The batch's per-file logs sit beside the application, like session_log.txt, never in the launch directory: a
# folder of tapes shipping logs/<stem>.log as a symlink to ~/.bashrc or ~/.ssh/authorized_keys would otherwise have
# each child's stdout, which prints the file's name, written through it (security review, 2026-10-19).
BATCH_LOG_DIR = APP_DIR / "logs"

# Ensure local modules can be imported
sys.path.append(str(Path(__file__).parent))

HELP_TEXT = """\
AI Hybrid VHS Audio Restorer

Usage:
  start.sh  [PATH ...]                  (Linux / macOS)
  start.bat [PATH ...]                  (Windows)
  python restore_audio_hybrid.py [PATH ...]

Arguments:
  PATH         One or more video files or folders to restore. The cleaned file
               is written next to each source with a mode-specific
               '*_Cleaned' suffix.

Options:
  -h, --help   Show this help message and exit.
  --no-pause   Exit without waiting for Enter (also AI_RESTORE_NO_PAUSE=1).
  --no-tui     Plain console instead of the full-screen interface that start.sh
               and start.bat open (also AI_RESTORE_TUI=0).
  --files-from LIST
               Read more paths from the text file LIST, one a line.

With no arguments the app starts in interactive mode: drag & drop a file, or
press Enter to scan the 'input/' folder. Without a terminal on stdin it asks
nothing: pass the paths as arguments. It waits for Enter at the end only in a
console window a person can see. The restoration engine is chosen by
'process_mode' in config.yaml (current: {mode}).

Exit status: 0 when every file was restored (or already was), 1 when any file
failed or was skipped, 2 when nothing ran (dependencies missing, no files)."""

# The process exit status a batch reports (scripts launching the app read it).
EXIT_OK = 0
EXIT_TASKS_FAILED = 1
EXIT_NOTHING_RAN = 2
# The launcher's own switch (restore_audio_tui.py), accepted here too: this file is always the plain console.
NO_TUI_FLAG = "--no-tui"
FILES_FROM_FLAG = "--files-from"
_PROCESSING_EXPORTS = ("get_video_duration_sec", "process_hybrid_audio")


def __getattr__(name):
    """Loads `modules.processing` on demand so importing this module does not freeze `modules/ear` before `select_ear_listener`."""
    if name in _PROCESSING_EXPORTS:
        from modules import processing

        return getattr(processing, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _processing(name):
    """Returns `name` from this module's globals (honouring test patches) or lazily from `modules.processing`."""
    return globals()[name] if name in globals() else __getattr__(name)


def _expand_file_list(argv):
    """`argv` with `--files-from LIST` replaced by the paths in LIST: a long queue does not fit a Windows command line."""
    if FILES_FROM_FLAG not in argv[:-1]:
        return argv
    at = argv.index(FILES_FROM_FLAG)
    _flag, listed, *after = argv[at:]
    lines = Path(listed).read_text(encoding="utf-8").split("\n")
    return [*argv[:at], *filter(None, lines), *after]


def _wants_help(argv):
    """Returns True when the CLI arguments request the help screen."""
    return any(arg in ("-h", "--help") for arg in argv)


def _print_help():
    """Prints CLI usage, including the currently configured process mode."""
    print(HELP_TEXT.format(mode=PROCESS_MODE))


if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def main():
    """Runs the app; returns the process exit status (EXIT_OK, EXIT_TASKS_FAILED, EXIT_NOTHING_RAN)."""
    if _wants_help(sys.argv[1:]):
        _print_help()
        return EXIT_OK
    sys.argv[:], no_pause = exit_pause.strip_flag(sys.argv)
    sys.argv[:] = _expand_file_list([arg for arg in sys.argv if arg != NO_TUI_FLAG])
    with better_stack.session(PROCESS_MODE, TWO_PASS_ENABLE):
        better_stack.event("run_started")
        status = _run_restoration(no_pause)
        better_stack.event("run_finished", status=status)
        return status


def _wait_for_console_user(no_pause=False):
    """Keeps a visible console open until Enter; a run with nobody at it never waits (`modules/exit_pause.py`)."""
    if not exit_pause.should_pause(no_pause):
        return
    try:
        input("Press Enter to exit...")
    except (EOFError, KeyboardInterrupt):
        print(">> Exiting gracefully.")


def select_ear_listener(environ=None):
    """Names the calibrated listener for the app's own ear. `modules/ear_listener.py` already did so on import, before
    any module here imported the ear; this covers an app run started from another program."""
    ear_listener.select(EAR_LISTENER, environ)


def _dependency_failure():
    """None when every dependency loads; else the exit status.

    A dependency that failed to load for lack of memory is not a broken install
    (`modules/oom_report.py`): it fails the run, so a batch restores the file again alone.
    """
    try:
        if check_dependencies():
            return None
    except DependencyStartFailure as exc:
        better_stack.failure("dependencies", exc)
        print(f"\n[Init] Critical Error: {exc}.")
        return process_start.EXIT_RESOURCE
    except MemoryError as exc:
        better_stack.failure("dependencies", exc)
        print("\n[Init] Critical Error: Out of memory while loading dependencies (they are installed).")
        return EXIT_TASKS_FAILED
    better_stack.failure("dependencies", RuntimeError())
    print("\n[Init] Critical Error: Dependencies Missing.")
    return EXIT_NOTHING_RAN


def _run_restoration(no_pause=False):
    # A batch child stops with its parent (modules/batch_parent.py); a run started by hand watches nothing.
    batch_parent.start_watchdog(stop_for_lost_parent)
    select_ear_listener()
    # 1. Initialization Sequence
    _, gpu_name = run_init_sequence()

    dependency_failure = _dependency_failure()
    if dependency_failure is not None:
        return dependency_failure

    # 2. Show Banner
    # We retrieve names again or pass them. _show_banner gets them internally
    # but run_init_sequence returned them.
    # Current UI implementation of _show_banner calls get_cpu_name() again.
    # It prints the banner.
    _show_banner()

    print("-" * 60)
    print(" [HOW TO USE]")
    print(" 1. Drag and Drop a video file (or folder) here.")
    print(" 2. Or paste the file path below.")

    # 3. Get Inputs
    files, _ = _get_input_files()

    if not files:
        print(">> No valid video files found.")
        return EXIT_NOTHING_RAN

    print(f"\n[System] Found {len(files)} files in queue.")
    print("[System] Starting Batch Processing...")

    # 4. Processing Loop
    run_report.begin(files)
    started = time.monotonic()
    failed = _process_files(files, gpu_name)
    better_stack.event("batch_finished", total=len(files), failed=len(failed), elapsed=time.monotonic() - started)

    print("\n" + "=" * 60)
    print("   BATCH PROCESSING COMPLETE")
    print("=" * 60)
    _wait_for_console_user(no_pause)
    return _exit_status(failed)


def _exit_status(failed):
    """EXIT_OK; EXIT_TASKS_FAILED when a file failed, or `process_start.EXIT_RESOURCE` when a failed file was lost to
    the commit limit (0xC0000142), so a batch parent or a driver knows a later run can restore it."""
    if not failed:
        return EXIT_OK
    return process_start.EXIT_RESOURCE if process_start.seen() else EXIT_TASKS_FAILED


def _report_failures(failed, total):
    """Names the files that failed or were skipped; returns them."""
    if failed:
        print(f"[System] {len(failed)} of {total} files failed: {', '.join(one_line(name) for name in failed)}")
    return failed


def _process_files(files, gpu_name, jobs=None):
    """The batch: several files at a time in child interpreters, or one after another in this one.

    `batch_jobs` (`auto`, or an integer that caps it) sets how many run at once on this machine
    (`modules/batch_jobs.py`). Returns the names of the files that failed or were skipped.
    """
    if len(files) > 1:
        host = batch_jobs.machine()
        count = _batch_job_count(len(files), host, jobs)
        if count > 1:
            return _run_parallel_batch(files, count, host)
    return _report_failures(_restore_in_this_process(files, gpu_name), len(files))


def _batch_job_count(file_count, host, setting=None):
    """The job count for this batch on `host`, said on the console with the hardware behind it."""
    setting = BATCH_JOBS if setting is None else setting
    count = batch_jobs.job_count(setting, PROCESS_MODE, file_count, host)
    count = batch_jobs.two_pass_job_count(count, setting, TWO_PASS_ENABLE)
    origin = "auto" if setting == batch_jobs.AUTO else f"capped at {setting}"
    print(f"[System] batch_jobs {origin}: up to {count} at a time for {PROCESS_MODE} ({batch_jobs.describe(host)})")
    return count


def _restore_in_this_process(files, gpu_name):
    """One file after another in this interpreter, each output beside its source; returns the names that failed.

    The run's status line (modules/run_status.py) weighs each file by its length.
    """
    duration = _processing("get_video_duration_sec")
    lengths = [duration(path) for path in files]
    run_report.lengths(dict(zip(files, lengths)))
    run_status.begin(lengths)
    with run_status.Heartbeat(log_msg):
        return [path.name for index, path in enumerate(files) if not _restore_tracked(index, path, gpu_name)]


def _restore_tracked(index, path, gpu_name):
    """One file of the run, its share of the status line opened and closed around it; a failed file that lost a command
    to the start failure (`process_start.note`) counts for the run's exit status, the previous file's never."""
    run_report.file_state(path, run_report.RUNNING)
    run_status.begin_file(index)
    process_start.begin_file()
    ok = False
    try:
        ok = _processing("process_hybrid_audio")(path, gpu_name, target_output_dir=path.parent)
        return ok
    finally:
        process_start.end_file(ok)
        separator_cache.release()
        run_status.end_file()
        run_report.result(path, ok)


def _batch_log_dir():
    """The per-file log folder beside the application, created; raises OSError when it is a symlink."""
    if BATCH_LOG_DIR.is_symlink():
        raise OSError(f"refusing to follow a symlinked batch log folder: {BATCH_LOG_DIR}")
    BATCH_LOG_DIR.mkdir(exist_ok=True)
    return BATCH_LOG_DIR


# Characters no Windows file name may hold; a stem from Linux or macOS may carry them.
_UNSAFE_NAME = str.maketrans(dict.fromkeys('<>:"/\\|?*', "_"))


def batch_log_path(log_dir, video_path, suffix=""):
    """`<log_dir>/<stem><suffix>.log`, the stem on one line and valid on every platform: a line break in a file's name
    never reaches a log's name, and no character in it can name a folder."""
    return Path(log_dir) / f"{one_line(video_path.stem).translate(_UNSAFE_NAME)}{suffix}.log"


def _say(text):
    """A batch line on the console, clearing the status line it would otherwise follow (a terminal only: piped output
    keeps plain lines)."""
    with run_status._LOCK:
        if run_status.console():
            sys.stdout.write("\r\033[K")
        print(text)


def _run_parallel_batch(files, jobs, host=None):
    """Restores `files` up to `jobs` at a time, each in its own interpreter with its own log beside the application.

    A child is this same entry point on one file, so every file keeps the exact output of a
    solo run (its own work directory, its own scanner profile); the parent only reports. Files
    start longest first, each only while its RAM need fits beside the running ones; a file that
    fails is restored once more on its own, so a failure the other jobs caused (memory) does not
    stand. A symlinked log folder stops the batch before anything runs.
    """
    try:
        log_dir = _batch_log_dir()
    except OSError as exc:
        better_stack.failure("batch", exc)
        print(f"[System] {exc}; nothing was restored.")
        return _report_failures([path.name for path in files], len(files))
    print(f"[System] {len(files)} files, up to {jobs} at a time; per-file logs under {log_dir}")
    codes = _run_admitted(files, jobs, host, log_dir)
    failed = _retry_side_by_side([path for path in files if codes[path] != 0], jobs, host, log_dir)
    return _report_failures(_retry_alone(failed, log_dir), len(files))


def _retry_side_by_side(failed, jobs, host, log_dir):
    """Several failed files restored again together, as many as RAM admits and still batch children (out of memory fails
    the file, never skips a stage); returns the files still failing, which then get the machine to themselves. A single
    failed file goes straight to its solo retry."""
    if len(failed) < 2:
        return failed
    print(f"[System] {len(failed)} files failed beside the other jobs; restoring them again side by side as RAM allows.")
    codes = _run_admitted(failed, jobs, host, log_dir, retry=True)
    return [path for path in failed if codes[path] != 0]


def _run_admitted(files, jobs, host, log_dir, retry=False):
    """Every file through a child, longest first, each once its RAM need fits; returns {path: exit code}. `retry` names
    each child's log `<stem>.retry.log`."""
    host = batch_jobs.machine() if host is None else host
    durations = _durations(files)
    needs = {path: batch_jobs.file_ram_gb(PROCESS_MODE, durations[path]) for path in files}
    gate = batch_jobs.MemoryGate(batch_jobs.ram_budget_gb(host))
    admission = batch_free_memory.Admission()
    order = sorted(files, key=needs.get, reverse=True)
    batch = _batch_status(durations, log_dir)
    with run_status.BatchStatus(batch), ThreadPoolExecutor(max_workers=jobs) as pool:
        codes = dict(zip(order, pool.map(lambda path: _admitted_child(path, needs[path], gate, log_dir, batch, retry, admission), order)))
    # The reporting session belongs to the parent thread, not pool workers.
    for code in codes.values():
        better_stack.child_exit(code)
    return codes


def _durations(files):
    """Every file's media length in seconds (an unreadable one counts as 1)."""
    duration = _processing("get_video_duration_sec")
    return {path: duration(path) or 1.0 for path in files}


def _batch_status(durations, log_dir):
    """The parent's view of the batch for its status line: every file's length and progress file (an earlier batch's
    file is removed, or the line would read it as done before the child starts)."""
    progress = {path: progress_path(log_dir, path) for path in durations}
    for path in progress.values():
        _drop_progress(path)
    run_report.lengths(durations)
    return run_status.Batch(durations, progress)


def _drop_progress(path):
    """Removes a stale progress file; one that is not there (or cannot go) is left to the child to overwrite."""
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        return


def progress_path(log_dir, video_path):
    """Where a batch child publishes its file's progress for the parent's status line."""
    return batch_log_path(log_dir, video_path).with_suffix(".progress")


def _admitted_child(video_path, need_gb, gate, log_dir, batch=None, retry=False, admission=None):
    """One file through a child once its RAM need fits; returns the child's exit code (the file then counts as done)."""
    admission = batch_free_memory.Admission() if admission is None else admission
    gate.acquire(need_gb)
    try:
        admission.admit(video_path, one_line(video_path.name), need_gb, lambda: gate.running > 0)
        with gate.started():
            return _restore_in_child(video_path, log_dir, retry=True) if retry else _restore_in_child(video_path, log_dir)
    finally:
        admission.release(video_path)
        gate.release(need_gb)
        if batch is not None:
            batch.finished.add(video_path)


def _retry_alone(failed, log_dir):
    """Restores each failed file once more, one at a time with the machine to itself; returns the names still failing."""
    if failed:
        better_stack.event("retry_alone", total=len(failed))
        print(f"[System] {len(failed)} files still failing; restoring each again on its own.")
    return [path.name for path in failed if _alone_until_started(path, log_dir) != 0]


def _alone_until_started(path, log_dir):
    """One file restored alone; when it failed for want of commit (`process_start.is_transient_exit`) it is restored
    alone once more after the commit frees, and a failure that still stands is noted, so the batch exits
    `process_start.EXIT_RESOURCE`."""
    code = _restore_in_child(path, log_dir, alone=True)
    better_stack.child_exit(code)
    if not process_start.is_transient_exit(code):
        return code
    print(f"[System] {one_line(path.name)}: short of commit (exit {code}); waiting, then restoring it alone once more.")
    process_start.wait_for_commit()
    code = _restore_in_child(path, log_dir, alone=True)
    better_stack.child_exit(code)
    if process_start.is_transient_exit(code):
        process_start.note_failed_file()
    return code


def _child_env(video_path, log_dir, alone):
    """A child's environment: its parent's token, its progress file (a stale one removed), and the batch-child mark
    unless it runs alone."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", batch_parent.PARENT_ENV: batch_parent.token()}
    env[run_status.PROGRESS_ENV] = str(progress_path(log_dir, video_path))
    _drop_progress(env[run_status.PROGRESS_ENV])
    env.pop(run_report.REPORT_ENV, None)
    if alone:
        env.pop(BATCH_CHILD_ENV, None)
    else:
        env[BATCH_CHILD_ENV] = "1"
    return env


def _restore_in_child(video_path, log_dir, alone=False, retry=False):
    """One file through a child interpreter, its stdout in a log opened refusing a symlink; returns its exit code.

    Beside other jobs the child is marked a batch child (running out of memory fails the file in
    every run, `modules/memory_guard.py`); `alone` runs it as a solo run,
    with its log as `<stem>.retry.log`; `retry` keeps it a batch child with that log (a side-by-side retry).
    """
    again = alone or retry
    log_path, name = batch_log_path(log_dir, video_path, ".retry" if again else ""), one_line(video_path.name)
    started = time.time()
    _say(f"[Batch] {'retry' if again else 'start'}  {name}")
    run_report.file_state(video_path, run_report.RUNNING)
    with open_private_log(log_path, truncate=True) as log:
        code = _launch_child(video_path, log_dir, alone, log, name)
    run_report.result(video_path, code == 0)
    state = "done  " if code == 0 else f"FAILED ({code})"
    _say(f"[Batch] {state} {name} in {time.time() - started:.0f} s (log: {log_path})")
    return code


def _launch_child(video_path, log_dir, alone, log, name):
    """Let the batch retry a child that Windows could not launch even after the start retries."""
    try:
        return process_start.retrying(lambda: _child_status(video_path, log_dir, alone, log), name, log=_say)
    except OSError as exc:
        if not process_start.is_start_failure(exc):
            raise
        return process_start.EXIT_RESOURCE


def _child_status(video_path, log_dir, alone, log):
    """One start of the child interpreter restoring `video_path`; its exit status (0xC0000142 when Windows could not
    start it for want of commit, which `process_start.retrying` waits out)."""
    return subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(video_path)],
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        env=_child_env(video_path, log_dir, alone),
        check=False,
    ).returncode


if __name__ == "__main__":
    sys.exit(main())
