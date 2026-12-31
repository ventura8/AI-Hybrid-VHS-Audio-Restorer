"""What a run tells the program that started it: `$AI_RESTORE_REPORT_FILE`, one JSON object replaced whole.

The text interface (`modules/tui`) runs the plain app as a child and reads this file. Nothing here changes a
restoration: without the variable every call returns at once, and a report that cannot be written is skipped.

    {"files": [{"path": ..., "state": "queued|running|done|failed", "length_s": 2530.0, "took_s": 811.0, "error": ""}],
     "file": {"length_s": ..., "elapsed_s": ..., "left_s": ..., "steps": [{"text", "state", "took_s", "left_s"}]},
     "fraction": 0.37, "left_s": 511.0, "elapsed_s": 302.0, "activity": "Restoring the whole tape"}
"""

import json
import os
import re
import threading
import time
from pathlib import Path

REPORT_ENV = "AI_RESTORE_REPORT_FILE"
QUEUED, RUNNING, DONE, FAILED = "queued", "running", "done", "failed"
WRITE_EVERY_S = 0.5
# A file's end may be the last write there is, so it is tried again while a reader has the report open.
END_TRIES, END_WAIT_S = 20, 0.02
REASON_RE = re.compile(r"\[(?:Error|Skip)\]\s*(.+)")
# The run counts a file of unknown length as one second.
UNKNOWN_S = 1.0


class Report:
    """The run's state and where it is written."""

    def __init__(self, target, paths):
        self.target = Path(target)
        self.states = dict.fromkeys((str(path) for path in paths), QUEUED)
        self.progress = {"fraction": 0.0, "left_s": None, "elapsed_s": 0.0, "activity": "", "file": None}
        self.lengths, self.started, self.took = {}, {}, {}
        self.errors, self.last_error = {}, ""
        self.lock = threading.Lock()
        self.written = float("-inf")

    def text(self):
        """The report as JSON."""
        files = [
            {
                "path": path,
                "state": state,
                "length_s": self.lengths.get(path),
                "took_s": self.took.get(path),
                "error": self.errors.get(path, ""),
            }
            for path, state in self.states.items()
        ]
        return json.dumps({"files": files, **self.progress})

    def enter(self, path, state, reason=None):
        """`path` is now `state`; a file that ends took the time since it last started. `reason` None: the last error said."""
        self.states[path] = state
        if state == FAILED:
            self.errors[path] = self.last_error if reason is None else reason
        if state == RUNNING:
            self.started[path], self.last_error = time.monotonic(), ""
        elif path in self.started:
            self.took[path] = time.monotonic() - self.started.pop(path)

    def finish(self):
        """Writes a file's end, again when that fails: no later write may come."""
        for _ in range(END_TRIES):
            if self.write():
                return
            time.sleep(END_WAIT_S)

    def write(self):
        """Replaces the file and says whether it could: a reader that has it open on Windows makes the replace fail."""
        self.written = time.monotonic()
        partial = self.target.with_suffix(".partial")
        try:
            partial.write_text(self.text(), encoding="utf-8")
            os.replace(partial, self.target)
        except OSError:
            self.written = float("-inf")
            return False
        return True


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


def file_state(path, state, reason=None):
    """`path` is now `state`; see `result` for `reason`."""
    report = _ACTIVE.get("report")
    if report is not None:
        with report.lock:
            report.enter(str(path), state, reason)
            if state in (DONE, FAILED):
                report.finish()
            else:
                report.write()


def said(line):
    """A log line: the last error before a file fails is its reason."""
    report = _ACTIVE.get("report")
    if report is not None:
        report.last_error = _reason(line) or report.last_error


def _reason(line):
    match = REASON_RE.search(str(line))
    return match[1].strip() if match else ""


def reason_in(log_path):
    """The last reason in the log of a file restored by a child of its own; "" when there is none."""
    try:
        with open(log_path, encoding="utf-8", errors="replace") as log:
            return next(filter(None, map(_reason, reversed(log.readlines()))), "")
    except OSError:
        return ""


def lengths(seconds_by_path):
    """How long each file plays, where that is known."""
    report = _ACTIVE.get("report")
    if report is not None:
        with report.lock:
            report.lengths = {str(path): seconds for path, seconds in seconds_by_path.items() if seconds and seconds > UNKNOWN_S}
            report.write()


def result(path, succeeded, reason=None):
    """`path` is finished; `reason` ("" for none found) when a child restored it, whose lines never came through here."""
    file_state(path, DONE if succeeded else FAILED, reason)


def progress(fraction, elapsed_s, left_s, activity="", file=None):
    """How far the whole run is; written at most every `WRITE_EVERY_S`. `file` is None before a file's figures are known,
    and {} where files run side by side and none has figures of its own."""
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
