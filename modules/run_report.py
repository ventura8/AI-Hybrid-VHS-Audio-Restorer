"""What a run tells the program that started it: `$AI_RESTORE_REPORT_FILE`, one JSON object replaced whole.

The text interface (`modules/tui`) runs the plain app as a child and reads this file. Nothing here changes a
restoration: without the variable every call returns at once, and a report that cannot be written is skipped.

    {"files": [{"path": ..., "state": "queued|running|done|failed", "length_s": 2530.0, "took_s": 811.0}],
     "file": {"length_s": ..., "elapsed_s": ..., "left_s": ..., "steps": [{"text", "state", "took_s", "left_s"}]},
     "fraction": 0.37, "left_s": 511.0, "elapsed_s": 302.0, "activity": "Restoring the whole tape"}
"""

import json
import os
import threading
import time
from pathlib import Path

REPORT_ENV = "AI_RESTORE_REPORT_FILE"
QUEUED, RUNNING, DONE, FAILED = "queued", "running", "done", "failed"
WRITE_EVERY_S = 0.5
# The run counts a file of unknown length as one second.
UNKNOWN_S = 1.0


class Report:
    """The run's state and where it is written."""

    def __init__(self, target, paths):
        self.target = Path(target)
        self.states = dict.fromkeys((str(path) for path in paths), QUEUED)
        self.progress = {"fraction": 0.0, "left_s": None, "elapsed_s": 0.0, "activity": "", "file": None}
        self.lengths, self.started, self.took = {}, {}, {}
        self.lock = threading.Lock()
        self.written = float("-inf")

    def text(self):
        """The report as JSON."""
        files = [
            {"path": path, "state": state, "length_s": self.lengths.get(path), "took_s": self.took.get(path)}
            for path, state in self.states.items()
        ]
        return json.dumps({"files": files, **self.progress})

    def enter(self, path, state):
        """`path` is now `state`; a file that ends took the time since it last started."""
        self.states[path] = state
        if state == RUNNING:
            self.started[path] = time.monotonic()
        elif path in self.started:
            self.took[path] = time.monotonic() - self.started.pop(path)

    def write(self):
        """Replaces the file; a reader that has it open on Windows makes the replace fail, and the next write says more."""
        self.written = time.monotonic()
        partial = self.target.with_suffix(".partial")
        try:
            partial.write_text(self.text(), encoding="utf-8")
            os.replace(partial, self.target)
        except OSError:
            self.written = float("-inf")


_ACTIVE = {}


def begin(paths, environ=None):
    """Starts reporting on `paths` when the environment names a report file."""
    target = (os.environ if environ is None else environ).get(REPORT_ENV)
    _ACTIVE.clear()
    if target:
        _ACTIVE["report"] = Report(target, paths)
        _ACTIVE["report"].write()


def reporting():
    """Whether a report is wanted."""
    return "report" in _ACTIVE


def file_state(path, state):
    """`path` is now `state`."""
    report = _ACTIVE.get("report")
    if report is not None:
        with report.lock:
            report.enter(str(path), state)
            report.write()


def lengths(seconds_by_path):
    """How long each file plays, where that is known."""
    report = _ACTIVE.get("report")
    if report is not None:
        with report.lock:
            report.lengths = {str(path): seconds for path, seconds in seconds_by_path.items() if seconds and seconds > UNKNOWN_S}
            report.write()


def result(path, succeeded):
    """`path` is finished."""
    file_state(path, DONE if succeeded else FAILED)


def progress(fraction, elapsed_s, left_s, activity="", file=None):
    """How far the whole run is; written at most every `WRITE_EVERY_S`."""
    report = _ACTIVE.get("report")
    if report is None:
        return
    with report.lock:
        report.progress = {"fraction": fraction, "left_s": left_s, "elapsed_s": elapsed_s, "activity": activity, "file": file}
        if time.monotonic() - report.written >= WRITE_EVERY_S:
            report.write()


def read(path):
    """The report at `path`; an empty dict before the first one, or while it is being replaced."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}
