"""The run's status line at the bottom of the console: the whole run's percentage, the file count, elapsed time and ETA.

The user (2026-12-01): "when processing: always show at the bottom statistics (eta, percentages) for all cases
(single file, batch)". One state per process:

- a single run (one file, or files one after another) weighs each file by its media length; inside a file the
  pipeline's `[Step n/m]` lines (`log_msg`), two-pass's stages (`two_pass_timing`) and each progress bar
  (`draw_progress_bar`) say how far it is;
- a batch child writes its file's fraction to `$AI_RESTORE_PROGRESS_FILE` (its stdout is a log, so it draws nothing);
  the parent reads every child's file each second and draws one line for the whole batch.

The line is appended to every progress bar and redrawn as the console's last line after every log message, so it
stays at the bottom. ETA is what the phases still to come cost at this machine's pace (`run_phases.py`), shown
once 1 % is done. `Heartbeat` keeps the line moving, and the log written, whatever a step says.
"""

import os
import re
import shutil
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from modules import run_phases, run_report
from modules.run_phases import format_duration

PROGRESS_ENV = "AI_RESTORE_PROGRESS_FILE"
STEP_RE = re.compile(r"\[Step (\d+)/(\d+)\]")
MIN_ETA_FRACTION = 0.01
POLL_S = 1.0
# A file still running never shows more than this.
MAX_RUNNING = 0.99
# A progress line is logged this often, always; a progress bar counts as moving for `BAR_QUIET_S`.
PROGRESS_S = 60.0
BAR_QUIET_S = 3.0
STAGE_TEXT = {
    run_phases.PREPARE: "Preparing",
    "pass 1": "Analysing the tape",
    "incumbent render": "Restoring the whole tape",
    "planned hiss versions": "Making the versions with less hiss",
    "incumbent alternates": "Restoring the other versions",
    "group regions": "Cutting the versions",
    "group incumbent gate": "Comparing the versions",
    "cluster gates": "Checking the choices",
    "whole-file check": "Checking the whole tape",
    "whole-file stitch": "Joining the chosen parts",
    "stitch": "Joining the chosen parts",
    "sync and mux": "Syncing and writing the video",
}
# The last two steps are the same in every plan; the ones before them are named by the log as they start.
LAST_STEPS = ("Syncing", "Writing the video")
ACTIVITY = run_phases.Activity()
_SEEN = {"log": 0.0, "bar": float("-inf")}


@dataclass
class Run:
    """One process's run: the media seconds of every file, what is done, and the current file's phases."""

    durations: list
    started: float = field(default_factory=time.time)
    done_s: float = 0.0
    files_done: int = 0
    current_s: float = 0.0
    phases: run_phases.Phases | None = None
    two_pass: bool = False
    step_text: str = "Preparing"
    step_names: dict = field(default_factory=dict)
    file_started: float = field(default_factory=time.time)
    pace_s: float = sum(cost for _name, cost in run_phases.TWO_PASS)
    shown: float = 0.0
    # The heartbeat reads the run while its files change.
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    def left_s(self):
        """The seconds the run still needs: the current file's phases, then the files after it at the same pace."""
        with self.lock:
            waiting = max(0.0, sum(self.durations) - self.done_s - self.current_s)
            if self.phases is None:
                return waiting * self.pace_s
            return self.phases.left() + waiting * self.phases.whole()

    def fraction(self):
        """How far the whole run is, by time; it never goes back."""
        with self.lock:
            left = self.left_s()
            if left <= 0.0:
                return 1.0
            elapsed = max(0.0, time.time() - self.started)
            self.shown = max(self.shown, min(MAX_RUNNING, elapsed / (elapsed + left)))
            return self.shown

    def start_file(self, index):
        """The file `index` (0-based) starts."""
        with self.lock:
            self.current_s = self.durations[index] if index < len(self.durations) else 1.0
            self.phases, self.two_pass, self.step_text = run_phases.Phases(self.current_s), False, "Preparing"
            self.step_names, self.file_started = {}, time.time()

    def file_view(self):
        """The file under way for the text interface: its length, its times and its steps; None between files."""
        with self.lock:
            if self.phases is None:
                return None
            steps = [
                {"text": self._step_name(name), "state": state, "took_s": took, "left_s": left}
                for name, state, took, left in self.phases.overview()
            ]
            times = {"elapsed_s": max(0.0, time.time() - self.file_started), "left_s": self.phases.left()}
            return {"length_s": self.current_s if self.current_s > run_report.UNKNOWN_S else None, **times, "steps": steps}

    def _step_name(self, name):
        last = dict(zip(self.phases.names()[-2:], LAST_STEPS)) if name.startswith("step ") else {}
        return self.step_names.get(name) or STAGE_TEXT.get(name) or last.get(name) or name.capitalize()

    def finish_file(self):
        """The current file is finished."""
        with self.lock:
            if self.phases is not None:
                self.pace_s = self.phases.whole()
            self.done_s += self.current_s
            self.files_done += 1
            self.current_s, self.phases = 0.0, None


_RUN = None
_LOCK = threading.Lock()


def begin(durations):
    """Starts the run's state for files of these media lengths (seconds; an unknown length counts as 1)."""
    global _RUN
    _RUN = Run([float(d) if d and d > 0 else 1.0 for d in durations], started=time.time())


def active():
    """Whether a run is being tracked."""
    return _RUN is not None


def begin_file(index):
    """The run's file `index` (0-based) starts."""
    if _RUN is not None:
        _RUN.start_file(index)


def end_file():
    """The current file is finished (restored, skipped or failed)."""
    if _RUN is not None:
        _RUN.finish_file()
        _publish()


def _phases():
    """The current file's phases, or None."""
    return _RUN.phases if _RUN is not None else None


def note_log(message):
    """Reads a `[Step n/m]` log line: the current file entered step n of m. Two-pass goes by its own stages."""
    run_report.said(message)
    match = STEP_RE.search(str(message))
    phases = _phases()
    if phases is None or not match:
        return
    _RUN.step_text = STEP_RE.split(str(message))[-1].strip(" .") or _RUN.step_text
    _RUN.step_names[f"step {match.group(1)}"] = _RUN.step_text
    if not _RUN.two_pass:
        _enter_step(phases, int(match.group(1)), int(match.group(2)))
    _publish()


def _enter_step(phases, number, count):
    plan = run_phases.STEP_PLANS.get(count, run_phases.FOUR_STEPS)
    if phases.plan is not plan:
        phases.replan(plan)
    phases.step(max(1, min(number, len(plan) - 1)))


@contextmanager
def stage(label):
    """A two-pass stage (`two_pass_timing.stage`) runs: the status line names it and the file's phases time it."""
    phases = _phases()
    if phases is not None:
        _enter_two_pass(phases)
        phases.begin(label)
    try:
        with ACTIVITY.stage(STAGE_TEXT.get(label, label.capitalize())):
            yield
    finally:
        if phases is not None:
            phases.end(label)


def _enter_two_pass(phases):
    if not _RUN.two_pass:
        _RUN.two_pass = True
        phases.replan(run_phases.TWO_PASS)


def end_two_pass():
    """Two-pass is over: a single pass that follows it goes by its steps again."""
    if _RUN is not None:
        _RUN.two_pass = False


def counted(items, total):
    """`items`, counted on the status line as the running stage's parts."""
    return ACTIVITY.counted(items, total)


def after_log(message, printed):
    """The run's status line follows a `[Step n/m]` line and is redrawn under every printed message."""
    note_log(message)
    if printed:
        redraw()


def note_percent(percent):
    """The running stage's own progress bar stands at `percent`."""
    _SEEN["bar"] = time.monotonic()
    phases = _phases()
    if phases is not None:
        phases.bar(max(0.0, min(100.0, float(percent))))
        _publish()


def _publish():
    """A batch child writes its file's fraction where its parent reads it; a run the text interface started reports."""
    if _RUN is not None and run_report.reporting():
        run_report.progress(_RUN.fraction(), time.time() - _RUN.started, _RUN.left_s(), _activity(), _RUN.file_view())
    path = os.environ.get(PROGRESS_ENV)
    if path and _RUN is not None:
        _write_fraction(path)


def _write_fraction(path):
    try:
        Path(path).write_text(f"{_RUN.fraction():.4f}", encoding="utf-8")
    except OSError:
        return


def line(fraction=None, started=0.0, counts=(0, 0)):
    """The status text: `Total 37.0% | files 2/5 | elapsed 0:05:02 | ETA 0:08:31`, the run's own by default. The run's
    ETA is what its phases still need, never read off its percentage, which cannot go back when the pace drops."""
    if fraction is None:
        run = _RUN
        return _status(run.fraction(), time.time() - run.started, (run.files_done, len(run.durations)), run.left_s())
    elapsed = time.time() - started
    return _status(fraction, elapsed, counts, elapsed * (1.0 - fraction) / max(fraction, MIN_ETA_FRACTION))


def _status(fraction, elapsed, counts, left):
    eta = format_duration(left) if fraction >= MIN_ETA_FRACTION else "--:--:--"
    return f"Total {fraction:5.1%} | files {counts[0]}/{counts[1]} | elapsed {format_duration(elapsed)} | ETA {eta}"


def _activity():
    """What the run is doing now, in words."""
    return ACTIVITY.text(_RUN.step_text if _RUN is not None else "")


def suffix(room):
    """` | <status>` when a run is tracked, the console is a terminal and `room` characters fit it; else empty."""
    if not (active() and console()):
        return ""
    text = f" | {line()}"
    return text if len(text) <= room else ""


def beside_bar(bar, short, columns):
    """The bar's line with the run's status after it; on a console too narrow for both, the status with the bar's
    label and numbers (`short`) in place of its drawing, so the total and the ETA always show."""
    if not (active() and console()):
        return bar
    status = suffix(columns - 1 - len(bar))
    return bar + status if status else f"   {line()} | {short}"


def console():
    """Whether stdout is a terminal (a batch child's stdout is its log file: it draws nothing)."""
    return bool(getattr(sys.stdout, "isatty", lambda: False)())


def redraw():
    """The status as the console's last line (no newline): the next print clears it first."""
    if active() and console():
        _write(_fitted(f"{line()} | {_activity()}"))


def _fitted(text):
    """`text` cut to one console line: a wrapped one could not be cleared."""
    return text[: max(20, shutil.get_terminal_size((80, 20)).columns - 5)]


def _write(text):
    with _LOCK:
        try:
            sys.stdout.write(f"\r\033[K   {text}")
            sys.stdout.flush()
        except (ValueError, OSError):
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

    def report(self):
        """The batch's progress, for the text interface."""
        fraction, elapsed = self.fraction(), time.time() - self.started
        left = elapsed * (1.0 - fraction) / fraction if fraction >= MIN_ETA_FRACTION else None
        run_report.progress(fraction, elapsed, left, f"{len(self.finished)} of {len(self.durations)} files finished", {})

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
        """The batch's line at the bottom of the console, and the text interface's report."""
        self.batch.report()
        if console():
            _write(self.batch.line())


class Heartbeat:
    """Keeps every step visible: the status line is redrawn every `POLL_S`, unless a progress bar draws it
    (`beside_bar`), and a progress line goes through `log` every `PROGRESS_S`, always (the user, 2026-12-30)."""

    def __init__(self, log):
        self.log = log
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="run-heartbeat", daemon=True)

    def __enter__(self):
        _SEEN["log"] = time.monotonic()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=5 * POLL_S)
        return False

    def _loop(self):
        while not self._stop.wait(POLL_S):
            self.tick()

    def tick(self):
        """One look at the run."""
        if _phases() is None:
            return
        _publish()
        now = time.monotonic()
        if now - _SEEN["log"] >= PROGRESS_S:
            _SEEN["log"] = now
            self.log(f"  [Progress] {_activity()} | {line()}")
        elif now - _SEEN["bar"] >= BAR_QUIET_S:
            redraw()
