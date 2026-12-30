import atexit
import collections
import contextlib
import contextvars
import datetime
import functools
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Set

from modules import batch_parent, log_context, oom_report, process_owner, process_start, process_watchdog, run_status, wav_rf64

try:
    import soundfile as sf
except ImportError:
    sf = None

try:
    import torch
except ImportError:
    torch = None

from .binary_lookup import VENV_DIR_NAME, _cargo_bin_dirs, _get_scripts_dirs, _resolve_binary

# Import config constants
from .config import DEBUG_LOGGING, LOG_FILE, PROCESS_MODE
from .ffmpeg_failures import is_deterministic_failure
from .hardware import get_nvidia_paths, prepare_runtime_library_paths
from .memory_guard import (
    has_allocation_message,
    has_memory_traceback,
    has_unrecoverable_marker,
    reraise_unrecoverable,
)
from .progress_layout import _adjust_bar_layout

DEFAULT_PROGRESS_DESCRIPTION = "Running..."

# === AUTO-CONFIGURE PATH ===
project_dir = Path(__file__).parent.parent.resolve()  # modules/..

# Anchored to the package, never the working directory: the model store is
# hundreds of MB, and a cwd-relative path silently re-downloads all of it
# whenever the CLI or start.sh is launched from outside the repository root.
MODELS_DIR = project_dir / "models"


scripts_dirs = _get_scripts_dirs(project_dir)
primary_scripts_dir = scripts_dirs[0] if scripts_dirs else (project_dir / VENV_DIR_NAME / "bin")

# 1. Base Binary Paths
FFMPEG_BIN = _resolve_binary("ffmpeg", scripts_dirs)
FFPROBE_BIN = _resolve_binary("ffprobe", scripts_dirs)


def _cathar_binary(env=None):
    """The Cathar CLI to shell out to.

    `AI_RESTORE_CATHAR_BIN` names a second build beside the validated one, so an
    upgrade can be measured on the tuning excerpts before it replaces the binary
    every other job resolves; otherwise the usual lookup (venv, then ~/.cargo/bin).
    """
    override = (os.environ if env is None else env).get("AI_RESTORE_CATHAR_BIN", "").strip()
    return override or _resolve_binary("cathar", scripts_dirs, extra_dirs=_cargo_bin_dirs())


CATHAR_BIN = _cathar_binary()

# 2. NVIDIA / CUDA Library Injection (Critical for Hybrid GPUs & Linux / Windows)
extra_paths = [str(p) for p in scripts_dirs]
extra_paths.extend(get_nvidia_paths())
prepare_runtime_library_paths()

current_path = os.environ.get("PATH", "")
path_list = current_path.split(os.pathsep)

added_any = False
for p in extra_paths:
    if p and p not in path_list:
        path_list.insert(0, p)
        added_any = True

if added_any:
    os.environ["PATH"] = os.pathsep.join(path_list)

_venv_scripts_missing = not scripts_dirs

# How many lines this process logged at each level. The stage cache reads the WARNING and
# ERROR count around a render: a stage that fell back after a failure logs one, and a
# fallback is never frozen into the cache (modules/stage_cache.py).
_LEVEL_COUNTS = collections.Counter()


def problem_count():
    """The WARNING and ERROR lines this process has logged so far."""
    return _LEVEL_COUNTS["WARNING"] + _LEVEL_COUNTS["ERROR"]


# The same WARNING and ERROR count kept per thread: a two-pass group render reads its own thread's
# count (modules/two_pass_reuse.py), so a warning on a concurrent render's thread does not mark it.
_THREAD_PROBLEMS = threading.local()


# The WARNING and ERROR count of the render running in this context (`render_problem_scope`): a two-pass group render
# counts the problems its helper threads log too (they run in a copy of its context, `submit_in_context`), and not a
# concurrent render's, which runs in a context of its own.
_RENDER_SCOPE = contextvars.ContextVar("render_problem_scope", default=None)
_SCOPE_LOCK = threading.Lock()


class ProblemScope:
    """A render's WARNING and ERROR count; an enclosing scope's count takes a nested scope's problems too."""

    def __init__(self, parent=None):
        self.parent = parent
        self.count = 0

    def add(self):
        """One problem added to this scope and every scope enclosing it."""
        scope = self
        with _SCOPE_LOCK:
            while scope is not None:
                scope.count += 1
                scope = scope.parent


@contextlib.contextmanager
def render_problem_scope():
    """A `ProblemScope` counting every WARNING and ERROR logged in this context while the block runs."""
    scope = ProblemScope(_RENDER_SCOPE.get())
    token = _RENDER_SCOPE.set(scope)
    try:
        yield scope
    finally:
        _RENDER_SCOPE.reset(token)


def submit_in_context(pool, fn, *args):
    """`pool.submit(fn, *args)` run in a copy of the caller's context, so the render scope follows into the worker."""
    return pool.submit(contextvars.copy_context().run, fn, *args)


def count_thread_problem():
    """Adds one WARNING or ERROR to the calling thread's count and to the render scope it runs in, if any."""
    _THREAD_PROBLEMS.count = thread_problem_count() + 1
    scope = _RENDER_SCOPE.get()
    if scope is not None:
        scope.add()


def thread_problem_count():
    """The WARNING and ERROR lines the calling thread has logged so far (audio-separator's included once watched)."""
    return getattr(_THREAD_PROBLEMS, "count", 0)


def _resolve_log_level(is_error, level):
    if is_error:
        return "ERROR"
    return level.upper()


def _should_print_log(console, effective_level):
    if effective_level == "DEBUG" and not DEBUG_LOGGING:
        return False
    return console


def _console_text(message):
    """The console form of a log message: its leading line breaks kept (spacing), every other line break or control
    character a space. A batch child's stdout is that file's log, so a line break in a file's name must not print as a
    line of its own (security review, 2026-10-19); the session log collapses the same way (`one_line`)."""
    message = str(message)
    body = message.lstrip("\n")
    lead, body = "\n" * (len(message) - len(body)), one_line(body)
    return lead + (body if body.startswith("   ") else f"   {body}")


def _print_log_message(message):
    text = _console_text(message)
    with run_status._LOCK:
        sys.stdout.write("\r\033[K")
        sys.stdout.flush()
        try:
            print(text)
        except UnicodeEncodeError:
            encoding = getattr(sys.stdout, "encoding", "utf-8") or "utf-8"
            print(text.encode(encoding, errors="backslashreplace").decode(encoding))


# The session log lives in the launch directory and every run appends to it; without a
# cap it grows for as long as the tool is used. One previous generation is kept.
LOG_ROTATE_BYTES = 10 * 1024 * 1024


def _rotate_log_file(log_file=None, limit=None):
    """Moves the session log aside once it passes the size cap; the previous generation is replaced."""
    log_file = Path(LOG_FILE if log_file is None else log_file)
    limit = LOG_ROTATE_BYTES if limit is None else limit
    return not log_file.is_symlink() and _rotate_if_over(log_file, limit)


def _rotate_if_over(log_file, limit):
    try:
        if log_file.stat().st_size < limit:
            return False
        os.replace(str(log_file), str(log_file.with_name(f"{log_file.name}.1")))
        return True
    except OSError:
        return False


# Line breaks and other control characters in a message (a filename may carry them on Linux and
# macOS) would let one call write several log lines; each collapses to a space.
_LOG_CONTROL = str.maketrans(dict.fromkeys([*range(0x00, 0x09), *range(0x0A, 0x20), 0x7F, 0x85, 0x2028, 0x2029], " "))


def one_line(message):
    """`message` as a single log line: every line break and control character becomes a space."""
    return str(message).translate(_LOG_CONTROL)


def open_private_log(log_file, truncate=False):
    """A log opened for writing (appended to, or truncated), refusing a symlink: O_NOFOLLOW where the platform has it,
    and an explicit check where it does not (Windows), so a planted link never redirects the write to another file."""
    log_file = Path(log_file)
    if log_file.is_symlink():
        raise OSError(f"refusing to follow a symlinked log: {log_file}")
    mode = os.O_TRUNC if truncate else os.O_APPEND
    flags = os.O_WRONLY | os.O_CREAT | mode | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    return os.fdopen(os.open(str(log_file), flags, 0o600), "w" if truncate else "a", encoding="utf-8")


def _open_log_for_append(log_file):
    """The session log opened for appending, refusing a symlink."""
    return open_private_log(log_file)


def _append_log_file(effective_level, clean_msg):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _rotate_log_file()
    with _open_log_for_append(LOG_FILE) as f:
        f.write(f"[{timestamp}] [{effective_level:5}] {one_line(clean_msg)}\n")


# The level counts and the log file are shared by two-pass's worker thread and the main thread.
_LOG_LOCK = threading.Lock()


def log_msg(message, is_error=False, console=True, level="INFO"):
    """
    Logs messages to console and log file.

    Args:
        message: The message to log.
        is_error: If True, marks as ERROR level (overrides 'level').
        console: If True, prints to console (unless level is DEBUG).
        level: Log level - 'INFO', 'DEBUG', or 'ERROR'. DEBUG never prints to console.
    """
    message = log_context.prefixed(message)
    effective_level = _resolve_log_level(is_error, level)
    with _LOG_LOCK:
        _LEVEL_COUNTS[effective_level] += 1
    if effective_level in ("WARNING", "ERROR"):
        count_thread_problem()
    should_print = _should_print_log(console, effective_level)

    if should_print:
        _print_log_message(message)
    run_status.after_log(message, should_print)

    clean_msg = message.strip()

    try:
        with _LOG_LOCK:
            _append_log_file(effective_level, clean_msg)
    except Exception:
        pass


if _venv_scripts_missing:
    log_msg(f"Venv Scripts not found at: {primary_scripts_dir}", level="DEBUG")


# === SUBPROCESS MANAGEMENT ===
_active_processes: Set[subprocess.Popen] = set()
# Once the run is stopping (`refuse_new_processes`, `process_owner.REFUSING`) no command starts. The flag is set,
# and every command started and registered, under the launch lock, so once `refuse_new_processes` returns
# each running command is in `_active_processes`, where the cleanup's snapshot finds it.
_launch_lock = process_owner.LAUNCH_LOCK


class RunStoppingError(RuntimeError):
    """A command was asked for after the run began stopping."""


def refuse_new_processes():
    """From now on this run starts no command; a launch under way finishes registering first."""
    with _launch_lock:
        process_owner.REFUSING = True


def stop_for_lost_parent():
    """A batch child whose parent is gone (`batch_parent.start_watchdog`): refuses new subprocesses, stops the running
    ones and exits; neither the log nor the cleanup can keep it alive."""
    with contextlib.suppress(Exception):
        log_msg("[System] The batch that started this file has stopped; stopping too.", is_error=True)
    with contextlib.suppress(Exception):
        refuse_new_processes()
        cleanup_subprocesses()
    os._exit(batch_parent.EXIT_PARENT_GONE)


def _start_process(cmd, **kwargs):
    """Starts and registers a command as one step against `refuse_new_processes` and `process_owner.stop`."""
    # The owner, not always this thread: a two-pass worker's render and the pools it starts share the worker's,
    # so its abort refuses and kills every command of the render (`two_pass_concurrency.Worker.abort`).
    owner = process_owner.current()
    with _launch_lock:
        if process_owner.REFUSING or owner in process_owner.STOPPED:
            raise RunStoppingError(f"The run is stopping; {cmd[0]} was not started.")
        process = subprocess.Popen(cmd, **kwargs)
        process.started_by = owner
        _active_processes.add(process)
    return process


def running_processes():
    """The running commands (each tagged `started_by`, its owner: `process_owner.current`)."""
    return list(_active_processes)


def _terminate_processes(processes, terminate_fn):
    for process in processes:
        try:
            if process.poll() is None:
                terminate_fn(process)
        except Exception:
            pass


def cleanup_subprocesses():
    """Terminates all registered active subprocesses."""
    if not _active_processes:
        return

    # Best-effort: a log that cannot flush must not keep the processes running.
    with contextlib.suppress(Exception):
        log_msg(f"\n[System] Cleaning up {_len_active()} processes...", level="DEBUG")
    active_processes = list(_active_processes)
    _terminate_processes(active_processes, lambda process: process.terminate())

    time.sleep(0.5)

    _terminate_processes(active_processes, lambda process: process.kill())
    _active_processes.clear()


def _len_active():
    return len(_active_processes)


def signal_handler(sig, frame):
    """Handles termination signals."""
    log_msg("\n[System] Termination signal received. Stopping...", is_error=True)
    cleanup_subprocesses()
    sys.exit(1)


# Register handlers
atexit.register(cleanup_subprocesses)
signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)
# Ctrl+Break and closing the console arrive as SIGBREAK; sys.platform reads "win32" there, never "Windows".
if sys.platform == "win32":
    sig_break = getattr(signal, "SIGBREAK", None)
    if sig_break is not None:
        signal.signal(sig_break, signal_handler)


def is_valid_audio(file_path):
    """
    Checks if a file exists, has content, and has a valid audio header.
    Returns False if corrupted, empty, or extremely short (<0.1s).
    """
    path = Path(file_path)
    if not _is_audio_candidate(path):
        return False

    if sf is None:
        return False

    duration = _read_audio_duration(path)
    return duration is not None and duration > 0.1


def _is_audio_candidate(path):
    try:
        if not path.exists():
            return False
        return path.stat().st_size >= 1024
    except OSError:
        return False


def _read_audio_duration(path):
    try:
        with sf.SoundFile(str(path)) as f:
            if f.frames <= 0 or f.samplerate <= 0:
                return None
            return f.frames / f.samplerate
    except Exception as exc:
        reraise_unrecoverable(exc)
        return None


def is_valid_video(file_path):
    """
    Checks if a video file exists and has reasonable size.
    Does not do full header check to avoid overhead, but filters empty files.
    """
    path = Path(file_path)
    if not path.exists():
        return False
    # 10KB minimum to be considered a successful video write
    # (Reduced from 1MB to support very short or low-bitrate SD clips)
    if path.stat().st_size < 10240:
        return False
    return True


def _probe_stream_types(file_path):
    """Returns the set of codec types ffprobe reports for a media container.

    Args:
        file_path: Path to the container to probe.

    Returns:
        set: Reported codec types (e.g. {"video", "audio"}); empty when the
            container is unreadable, corrupt, or ffprobe is unavailable.
    """
    cmd = [
        FFPROBE_BIN,
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(file_path),
    ]
    try:
        output = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=30)
    except Exception:
        return set()
    return {line.strip() for line in output.decode("utf-8", "replace").splitlines() if line.strip()}


@functools.cache
def _ffmpeg_has_filter(binary, filter_name):
    """Check a resolved binary's filters. Startup failures must escape the cache."""
    result = oom_report.successful_probe("FFmpeg -filters", [binary, "-filters"], log_msg, stdout=subprocess.PIPE, timeout=15)
    if result is None:
        return False
    text = result.stdout.decode("utf-8", "replace")
    return any(parts[1] == filter_name for line in text.splitlines() if len(parts := line.split()) >= 2)


def ffmpeg_has_filter(filter_name):
    """Check for a filter, caching independently for each FFmpeg executable."""
    return _ffmpeg_has_filter(FFMPEG_BIN, filter_name)


def is_verified_video(file_path):
    """Strictly validates a restored output by probing its container and streams.

    Unlike is_valid_video, which only filters missing or undersized files, this
    verifies that the container actually parses and carries both a video and an
    audio stream, so truncated or corrupt outputs stay eligible for restoration.

    Args:
        file_path: Candidate output video path.

    Returns:
        bool: True only for a readable container holding video and audio streams.
    """
    if not is_valid_video(file_path):
        return False
    return {"video", "audio"}.issubset(_probe_stream_types(file_path))


def format_time(seconds):
    """Formats seconds as HH:MM:SS.mm"""
    if seconds < 0:
        seconds = 0
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}".replace(".", ",")


def parse_ffmpeg_time(line):
    """Extracts time=HH:MM:SS.mm from FFmpeg output."""
    match = re.search(r"time=(\d{2}):(\d{2}):(\d{2})\.(\d{2})", line)
    if match:
        h, m, s, ms = map(int, match.groups())
        return h * 3600 + m * 60 + s + ms / 100.0
    return None


# Import drawing from UI - WAIT, UI depends on Utils for time/etc.
# Circular dependency risk if UI needs format_time and Utils needs draw_progress_bar.
# run_command_with_progress calls draw_progress_bar.
# So utils needs ui?
# Let's put UI components (draw_progress_bar) in utils OR
# move run_command_with_progress to ui?
# run_command_with_progress is logic, but has UI.
# Maybe I should put draw_progress_bar in utils as well?
# Or make a separate `ui_base`?
# I will put draw_progress_bar and format_time ALL in utils.py for now to avoid circular deps.
# The plan said `modules/ui.py` has `draw_progress_bar`.
# If I stick to the plan, `utils` needs to import `ui`. `ui` needs `utils` (for format_time?).
# Logic: `utils` is low level. `ui` is high level.
# `run_command_with_progress` is high level util?
# I'll put `draw_progress_bar` and `run_command_with_progress` ALL in `utils.py` for simplicity/robustness against circular deps.
# And `modules/ui.py` will just have the CLI/Banner stuff (`_show_banner`, `_get_input_files`).
# That seems safer.


# Global Thread Locks and State for UI
_print_lock = threading.Lock()
_last_bar_time = 0
_last_bar_pc = -1.0


def _time_progress_part(media_sec, elapsed_sec, total_duration):
    if media_sec is not None:
        current_str = format_time(media_sec)
        if total_duration:
            return f"{current_str} / {format_time(total_duration)}"
        return current_str
    if elapsed_sec is not None:
        return format_time(elapsed_sec)
    return None


def _eta_progress_part(percent, elapsed_sec):
    if percent <= 0 or percent >= 100 or elapsed_sec is None:
        return None
    total_est = (elapsed_sec / percent) * 100
    eta_sec = total_est - elapsed_sec
    return f"ETA {format_time(eta_sec).split(',')[0]}"


def _speed_progress_part(media_sec, elapsed_sec):
    if media_sec is None or elapsed_sec is None or elapsed_sec <= 0.1:
        return None
    speed = media_sec / elapsed_sec
    return f"{speed:5.2f}x"


def _build_progress_info(percent, elapsed_sec, media_sec, total_duration=None):
    """
    Builds the info string: 74.3% | 00:20:43,400 / 00:27:52,777 | ETA 00:00:39 | 10.76x
    """
    parts = [f"{percent:5.1f}%"]
    for extra_part in [
        _time_progress_part(media_sec, elapsed_sec, total_duration),
        _eta_progress_part(percent, elapsed_sec),
        _speed_progress_part(media_sec, elapsed_sec),
    ]:
        if extra_part:
            parts.append(extra_part)

    return " | ".join(parts)


def _get_terminal_columns(default=79):
    try:
        return shutil.get_terminal_size((80, 20)).columns - 1
    except Exception:
        return default


def _format_bar_characters(filled_length, empty_length):
    """Generates bar string with unicode blocks or ASCII fallback if encoding fails."""
    encoding = getattr(sys.stdout, "encoding", None)
    if not isinstance(encoding, str):
        encoding = "utf-8"
    try:
        "█░".encode(encoding)
        return "█" * filled_length + "░" * empty_length
    except (UnicodeEncodeError, LookupError, TypeError):
        return "#" * filled_length + "-" * empty_length


def _write_bar_safely(line_content):
    """Writes progress bar string to stdout, falling back to ASCII on encoding errors."""
    try:
        sys.stdout.write(f"\r\033[K{line_content}")
        sys.stdout.flush()
    except UnicodeEncodeError:
        safe_content = line_content.encode("ascii", errors="replace").decode("ascii")
        sys.stdout.write(f"\r\033[K{safe_content}")
        sys.stdout.flush()


def _draw_bar_line(width, filled_length, info_str, label=""):
    """Draws the final bar line with explicit clearing and no-wrap safety."""
    bar = _format_bar_characters(filled_length, width - filled_length)

    # Standardized 3-space padding
    if label:
        line_content = f"   {label}[{bar}] {info_str}"
    else:
        line_content = f"   [{bar}] {info_str}"

    # Terminal width safety; the run's status always shows beside the bar (modules/run_status.py)
    cols = _get_terminal_columns()
    line_content = run_status.beside_bar(line_content, f"{label}{info_str}", cols)
    if len(line_content) >= cols:
        line_content = line_content[: cols - 1]

    with _print_lock:
        _write_bar_safely(line_content)


def draw_progress_bar(percent, label="", width=20, elapsed_sec=None, media_sec=None, total_duration=None):
    """
    Draws a modern visual progress bar with rate-limiting.
    """
    global _last_bar_time, _last_bar_pc

    percent = max(0.0, min(100.0, float(percent)))
    run_status.note_percent(percent)
    now = time.time()

    # Rate limit: Max 20 FPS, but always allow 0%, 100%, or major jumps
    if now - _last_bar_time < 0.05 and abs(percent - _last_bar_pc) < 1.0 and 0 < percent < 100:
        return

    _last_bar_time = now
    _last_bar_pc = percent

    columns = _get_terminal_columns()

    # Build Info String
    info_str = _build_progress_info(percent, elapsed_sec, media_sec, total_duration)

    # Clean label and ensure it has spacing if present
    clean_label = re.sub(r"[\r\n]", "", label).strip()

    # Layout Adjustment
    width, info_str, final_label = _adjust_bar_layout(width, info_str, clean_label, columns)

    if width < 2:
        width = 2

    filled_length = int(width * percent // 100)

    _draw_bar_line(width, filled_length, info_str, final_label)


# A percentage as a command prints it, and the lines this app draws itself: a child process of ours restarts its
# bar at every small step, so its percentage says nothing about the whole child.
PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)%\s*[|:]")
OWN_LINE_RE = re.compile(r"\]\s+\d+\.\d%|\bTotal \d+\.\d%")


def _parse_tqdm_progress(line, tqdm_re):
    """Parses TQDM progress lines, returning only the percentage for our own bar."""
    match = None if OWN_LINE_RE.search(line) else tqdm_re.search(line)
    if not match:
        return None, None

    return float(match.group(1)), ""


def _update_ffmpeg_progress(line, duration, description, start_time):
    current_time = parse_ffmpeg_time(line)
    if current_time is None or not duration:
        return False
    percent = (current_time / duration) * 100
    elapsed = time.time() - start_time
    draw_progress_bar(percent, description, elapsed_sec=elapsed, media_sec=current_time, total_duration=duration)
    return True


def _should_skip_output_line(line):
    return "muxing overhead" in line.lower()


def _should_emit_tqdm_progress(process, percent):
    if not hasattr(process, "_last_pc"):
        return True
    return abs(percent - process._last_pc) >= 0.1 or percent in [0, 100]


def _update_tqdm_progress(process, percent, tqdm_info, description, duration, start_time):
    elapsed = time.time() - start_time
    media_sec = (percent / 100) * duration if duration else None
    if not _should_emit_tqdm_progress(process, percent):
        return
    process._last_pc = percent
    label = f"{description} {tqdm_info}" if tqdm_info else description
    draw_progress_bar(percent, label, elapsed_sec=elapsed, media_sec=media_sec)


def _handle_progress_output_line(process, line, start_time, duration, description, tqdm_re):
    if _update_ffmpeg_progress(line, duration, description, start_time):
        return
    if _should_skip_output_line(line):
        return

    percent, tqdm_info = _parse_tqdm_progress(line, tqdm_re)
    if percent is not None:
        _update_tqdm_progress(process, percent, tqdm_info, description, duration, start_time)


def _monitor_process_output(process, start_time, duration, description, tqdm_re):
    """Monitors process stdout for progress updates; returns the last 20 lines, led by an unrecoverable
    out-of-memory line printed earlier (`_with_marker`)."""
    output_buffer = collections.deque(maxlen=20)
    marker = None

    for line in _output_lines(process):
        output_buffer.append(line)
        marker = _unrecoverable_line(line, marker)
        _handle_progress_output_line(process, line, start_time, duration, description, tqdm_re)
    return _with_marker(output_buffer, marker)


def _output_lines(process):
    """The child's non-empty output lines until it has exited and its pipe is drained."""
    while True:
        line = process.stdout.readline()
        if not line and process.poll() is not None:
            return
        if line:
            yield line


def _unrecoverable_line(line, marker):
    """Keep the latest allocation diagnostic until the child supplies an explicit out-of-memory marker."""
    if marker and has_unrecoverable_marker(marker):
        return marker
    if has_memory_traceback(line) or has_allocation_message(line):
        return line
    return marker


def _with_marker(output_buffer, marker):
    """The output tail, led by the child's unrecoverable out-of-memory line when it scrolled out of the tail, so a
    parent reading the error's output still finds the marker however many lines followed it."""
    if marker is None or marker in output_buffer:
        return output_buffer
    return [marker, *output_buffer]


def _cleanup_after_monitor_error(process):
    """Best-effort child cleanup used after monitor failures."""
    if process.poll() is not None:
        return True

    try:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
    except Exception:
        return False

    return process.poll() is not None


def _prepare_process_environment(env):
    prepared_env = os.environ.copy()
    if env is not None:
        prepared_env.update(env)
    prepared_env["PYTHONIOENCODING"] = "utf-8"
    return prepared_env


def _drain_process_output(process, start_time, duration, description, tqdm_re):
    try:
        return _monitor_process_output(process, start_time, duration, description, tqdm_re)
    except Exception as monitor_exc:
        if _cleanup_after_monitor_error(process):
            _active_processes.discard(process)
        raise monitor_exc


def _handle_command_failure(cmd, output_buffer):
    sys.stdout.write("\n")
    log_msg(f"\n[Error] Command {cmd[0]} failed. Last output:", is_error=True)
    for err_line in output_buffer:
        log_msg(f"  > {err_line.strip()}", is_error=True)
    raise subprocess.CalledProcessError(1, cmd)


def _finish_command(process, cmd, description, start_time, duration, output_buffer):
    process.wait()
    _active_processes.discard(process)

    if process.returncode == 0:
        elapsed = time.time() - start_time
        draw_progress_bar(100.0, description, elapsed_sec=elapsed, media_sec=duration)
        sys.stdout.write("\n")
        return

    sys.stdout.write("\n")
    log_msg(f"\n[Error] Command {cmd[0]} failed. Last output:", is_error=True)
    for err_line in output_buffer:
        log_msg(f"  > {err_line.strip()}", is_error=True)

    # The tail rides on the error so a retry can tell a deterministic failure from a lack of memory.
    raise subprocess.CalledProcessError(process.returncode, cmd, output="".join(output_buffer))


def run_command_with_progress(cmd, env=None, description=DEFAULT_PROGRESS_DESCRIPTION, total_duration=None, timeout=None):
    """
    Runs a subprocess and parses progress from its output.
    Supports FFmpeg and TQDM-style output.

    With `timeout` (seconds) a hung command's whole process tree is killed and `subprocess.TimeoutExpired` raised.
    A command Windows could not start for want of commit (0xC0000142) is waited for and started again
    (`modules/process_start.py`). Returns the last lines the command printed.
    """
    label = Path(str(cmd[0])).name
    once = functools.partial(_run_command_once, cmd, env, description, total_duration, timeout)
    return process_start.retrying(once, label, log=lambda text: log_msg(text, is_error=True))


def _run_command_once(cmd, env, description, total_duration, timeout):
    """One run of `run_command_with_progress`'s command; the tail of its output."""
    start_time = time.time()
    sys.stdout.write("\n")  # Ensure we start on a new line
    sys.stdout.flush()
    env = _prepare_process_environment(env)

    process = _start_process(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, encoding="utf-8", errors="replace"
    )

    duration = max(0.1, total_duration) if total_duration else None
    drain = functools.partial(_drain_process_output, process, start_time, duration, description, PERCENT_RE)
    output_buffer = process_watchdog.watched(process, cmd, timeout, drain, _active_processes.discard)
    _finish_command(process, cmd, description, start_time, duration, output_buffer)
    return "".join(output_buffer)


def _clear_cuda_retry_state():
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
    import gc

    gc.collect()


def attempt_run_with_retry(command_builder_func, initial_batch_size, description=DEFAULT_PROGRESS_DESCRIPTION, total_duration=None):
    """
    Retries a command with reduced GPU batch sizes on OOM; a start failure that outlasted
    `process_start.retrying` is raised at once.
    command_builder_func: Accepts 'batch_size' (int), returns [cmd, args...].
    """
    current_batch_size = initial_batch_size

    while True:
        try:
            cmd = command_builder_func(current_batch_size)
            # Use run_command_with_progress to get %, ETA, and Speed
            run_command_with_progress(cmd, description=f"{description} (BS:{current_batch_size})", total_duration=total_duration)
            return True  # Success

        except subprocess.CalledProcessError as e:
            if current_batch_size > 1 and not process_start.is_start_failure(e):
                log_msg("    [Warning] GPU failed. Retrying with reduced batch...", is_error=True)
                _clear_cuda_retry_state()
                current_batch_size = max(1, current_batch_size // 2)
            else:
                raise e


def _remove_if_exists(path):
    if path.exists():
        path.unlink()


def _replace_with_valid_audio(temp_path, final_path):
    if not is_valid_audio(temp_path):
        log_msg(f"[Error] Atomic Save Failed: {temp_path} is invalid.", is_error=True)
        _remove_if_exists(temp_path)
        return False
    os.replace(str(temp_path), str(final_path))
    return True


def _retry_with_fewer_threads(error, threads):
    """Whether a failed CPU run is worth another try on fewer threads; a deterministic failure (ffmpeg_failures) is not,
    nor a start failure that already outlasted `process_start.retrying` (fewer threads would only wait it out again)."""
    if threads <= 1 or process_start.is_start_failure(error):
        return False
    if is_deterministic_failure(error):
        log_msg("    [Error] The command failed for a reason fewer threads cannot change; not retrying.", is_error=True)
        return False
    return True


def attempt_cpu_run_with_retry(command_builder_func, initial_threads, description=DEFAULT_PROGRESS_DESCRIPTION, total_duration=None):
    """
    Retries a CPU-bound command with reduced threads on RAM OOM.
    command_builder_func: Accepts 'threads' (int), returns [cmd, args...].
    A failure whose output names a deterministic cause (a missing stream, an unreadable input,
    an unknown filter; modules/ffmpeg_failures.py) is raised at once.
    """
    current_threads = initial_threads

    while True:
        try:
            cmd = command_builder_func(current_threads)
            # If we don't have duration, use standard print
            if total_duration is None:
                print(f"      {description} (Threads: {current_threads})")

            run_command_with_progress(cmd, description=description, total_duration=total_duration)

            return True  # Success

        except subprocess.CalledProcessError as e:
            if not _retry_with_fewer_threads(e, current_threads):
                raise e
            log_msg("    [Warning] CPU failed. Retrying with fewer threads...", is_error=True)
            current_threads = max(1, current_threads // 2)

            # Cleanup RAM
            import gc

            gc.collect()


def _save_audio_atomic(file_path, data, sample_rate, subtype="FLOAT"):
    """
    Saves audio to a temporary file, then renames it to the final path.
    This prevents corrupted partial files if the process is interrupted.
    """
    path = Path(file_path)
    # Use .tmp.wav to ensure soundfile and is_valid_audio recognize the format
    temp_path = path.with_suffix(f".tmp{path.suffix}")

    if sf is None:
        log_msg(f"[Error] Failed to save audio {path}: soundfile is not installed.", is_error=True)
        return False

    try:
        frames, channels = (tuple(getattr(data, "shape", (len(data),))) + (1,))[:2]
        extra = {"format": wav_rf64.sf_format(frames, channels, subtype or "FLOAT")} if path.suffix.lower() == ".wav" else {}
        sf.write(str(temp_path), data, sample_rate, subtype=subtype, **extra)
        return _replace_with_valid_audio(temp_path, path)

    except Exception as e:
        try:
            _remove_if_exists(temp_path)
        finally:
            # A cleanup error must not hide an allocation failure from the caller's fallback guard.
            reraise_unrecoverable(e)
        log_msg(f"[Error] Failed to save audio {path}: {e}", is_error=True)
        return False


# Need to import torch at end or lazily?
# attempt_run_with_retry uses torch.cuda.is_available.
# I need 'import torch' at top.


def _check_ai_mode_tools(mode, record_missing):
    if mode in ("hybrid", "denoise_only", "auto", "multipass_auto", "multipass", "auto_pure", "pure", "auto_pure_linear"):
        record_missing("Audio-Separator", ["audio-separator", "--help"])
    if mode in ("hybrid", "multipass_auto", "multipass", "auto"):
        record_missing("Resemble-Enhance", [sys.executable, "-c", "import resemble_enhance"])


def _check_mode_specific_tools(mode, record_missing):
    _check_ai_mode_tools(mode, record_missing)
    if mode in ("cathar", "cathar_vhs"):
        record_missing("Cathar", [CATHAR_BIN, "--version"])
    if mode == "arnndn_speech" and not ffmpeg_has_filter("arnndn"):
        record_missing("FFmpeg-arnndn-filter", None)


def check_dependencies(process_mode=None):
    """Verifies external tools and library dependencies based on active process mode."""
    mode = process_mode or PROCESS_MODE
    missing = []

    def _record_missing(name, command):
        if command is None:
            missing.append(name)
            return
        if not oom_report.probe_succeeds(name, command, log_msg):
            missing.append(name)

    # FFmpeg and FFprobe are universally required across all modes
    _record_missing("FFmpeg", [FFMPEG_BIN, "-version"])
    _record_missing("FFprobe", [FFPROBE_BIN, "-version"])
    _check_mode_specific_tools(mode, _record_missing)

    if missing:
        log_msg(f"CRITICAL: Missing: {', '.join(missing)}", is_error=True)
        log_msg(f"Search Path: {os.environ.get('PATH', '')}", is_error=True)
        return False
    return True
