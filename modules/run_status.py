"""The run's status line at the bottom of the console: the whole run's percentage, the file count, elapsed time and ETA.

The user (2026-12-01): "when processing: always show at the bottom statistics (eta, percentages) for all cases
(single file, batch)". One state per process:

- a single run (one file, or files one after another) weighs each file by its media length; inside a file the
  pipeline's `[Step n/m]` lines (`log_msg`) and each stage's progress bar (`draw_progress_bar`) say how far it is;
- a batch child writes its file's fraction to `$AI_RESTORE_PROGRESS_FILE` (its stdout is a log, so it draws nothing);
  the parent reads every child's file each second and draws one line for the whole batch.

The line is appended to every progress bar and redrawn as the console's last line after every log message, so it
stays at the bottom. ETA is the elapsed time scaled by what is left, shown once 1 % is done.
"""

import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

PROGRESS_ENV = "AI_RESTORE_PROGRESS_FILE"
STEP_RE = re.compile(r"\[Step (\d+)/(\d+)\]")
MIN_ETA_FRACTION = 0.01
POLL_S = 1.0


def format_duration(seconds):
    """`H:MM:SS`."""
    seconds = max(0, int(seconds))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


@dataclass
class Run:
    """One process's run: the media seconds of every file, what is done, and where the current file stands."""

    durations: list
    started: float = field(default_factory=time.time)
    done_s: float = 0.0
    files_done: int = 0
    current_s: float = 0.0
    step: int = 0
    steps: int = 4
    step_percent: float = 0.0

    @property
    def total_s(self):
        """Every file's media seconds, with a safe denominator for an empty run."""
        return float(sum(self.durations)) or 1.0

    def file_fraction(self):
        """How far the current file is: its finished steps plus the running stage's share."""
        if self.step <= 0:
            return 0.0
        return min(1.0, (self.step - 1 + self.step_percent / 100.0) / max(1, self.steps))

    def fraction(self):
        """How far the whole run is, by media seconds."""
        return min(1.0, (self.done_s + self.current_s * self.file_fraction()) / self.total_s)


_RUN = None
_LOCK = threading.Lock()


def begin(durations):
    """Starts the run's state for files of these media lengths (seconds; an unknown length counts as 1)."""
    global _RUN
    _RUN = Run([float(d) if d and d > 0 else 1.0 for d in durations])


def active():
    """Whether a run is being tracked."""
    return _RUN is not None


def begin_file(index):
    """The run's file `index` (0-based) starts."""
    if _RUN is not None:
        _RUN.current_s = _RUN.durations[index] if index < len(_RUN.durations) else 1.0
        _RUN.step, _RUN.step_percent = 0, 0.0


def end_file():
    """The current file is finished (restored, skipped or failed)."""
    if _RUN is not None:
        _RUN.done_s += _RUN.current_s
        _RUN.files_done += 1
        _RUN.current_s, _RUN.step, _RUN.step_percent = 0.0, 0, 0.0
        _publish()


def note_log(message):
    """Reads a `[Step n/m]` log line: the current file entered step n of m."""
    match = STEP_RE.search(str(message))
    if _RUN is not None and match:
        _RUN.step, _RUN.steps, _RUN.step_percent = int(match.group(1)), int(match.group(2)), 0.0
        _RUN.step = max(1, min(_RUN.step, _RUN.steps))
        _publish()


def after_log(message, printed):
    """The run's status line follows a `[Step n/m]` line and is redrawn under every printed message."""
    note_log(message)
    if printed:
        redraw()


def note_percent(percent):
    """The running stage's own progress bar stands at `percent`."""
    if _RUN is not None:
        _RUN.step = max(_RUN.step, 1)
        _RUN.step_percent = max(0.0, min(100.0, float(percent)))
        _publish()


def _publish():
    """A batch child writes its file's fraction where its parent reads it."""
    path = os.environ.get(PROGRESS_ENV)
    if path and _RUN is not None:
        try:
            Path(path).write_text(f"{_RUN.fraction():.4f}", encoding="utf-8")
        except OSError:
            return


def line(fraction=None, started=None, counts=None):
    """The status text: `Total 37% | files 2/5 | elapsed 0:05:02 | ETA 0:08:31` (the run's own state by default)."""
    run = _RUN
    fraction = run.fraction() if fraction is None else fraction
    started = run.started if started is None else started
    done, total = counts if counts is not None else (run.files_done, len(run.durations))
    elapsed = time.time() - started
    eta = format_duration(elapsed * (1.0 - fraction) / fraction) if fraction >= MIN_ETA_FRACTION else "--:--:--"
    return f"Total {fraction:5.1%} | files {done}/{total} | elapsed {format_duration(elapsed)} | ETA {eta}"


def suffix(room):
    """` | <status>` when a run is tracked, the console is a terminal and `room` characters fit it; else empty."""
    if not (active() and console()):
        return ""
    text = f" | {line()}"
    return text if len(text) <= room else ""


def console():
    """Whether stdout is a terminal (a batch child's stdout is its log file: it draws nothing)."""
    return bool(getattr(sys.stdout, "isatty", lambda: False)())


def redraw():
    """The status as the console's last line (no newline): the next print clears it first."""
    if active() and console():
        _write(line())


def _write(text):
    with _LOCK:
        try:
            sys.stdout.write(f"\r\033[K   {text}")
            sys.stdout.flush()
        except (UnicodeEncodeError, ValueError, OSError):
            return


def read_fraction(path):
    """A child's published fraction, 0 when it has written none yet."""
    try:
        return max(0.0, min(1.0, float(Path(path).read_text(encoding="utf-8"))))
    except (OSError, ValueError):
        return 0.0


@dataclass
class Batch:
    """A parallel batch as its parent sees it: every file's length, its progress file and whether it finished."""

    durations: dict
    progress: dict = field(default_factory=dict)
    finished: set = field(default_factory=set)
    started: float = field(default_factory=time.time)

    def fraction(self):
        """The batch's progress by media seconds: finished files whole, running ones by their published fraction."""
        total = sum(self.durations.values()) or 1.0
        done = sum(seconds * self._file_fraction(path) for path, seconds in self.durations.items())
        return min(1.0, done / total)

    def _file_fraction(self, path):
        if path in self.finished:
            return 1.0
        return read_fraction(self.progress[path]) if path in self.progress else 0.0

    def line(self):
        """The batch's status text."""
        return line(self.fraction(), self.started, (len(self.finished), len(self.durations)))


class BatchStatus:
    """The parent's status line for a parallel batch, redrawn every `POLL_S` from the children's progress files."""

    def __init__(self, batch):
        self.batch = batch
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=2 * POLL_S)
        return False

    def _loop(self):
        while not self._stop.wait(POLL_S):
            self.draw()

    def draw(self):
        """The batch's line at the bottom of the console."""
        if console():
            _write(self.batch.line())
