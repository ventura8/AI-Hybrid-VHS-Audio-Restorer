"""The files to restore: what was added, what each one's state is, and what was left out and why."""

from dataclasses import dataclass
from pathlib import Path

from modules import run_report
from modules.config import CLEANED_OUTPUT_SUFFIXES, EXTS, OUTPUT_SUFFIX_BY_MODE, PROCESS_MODE

WAITING, RUNNING, DONE, FAILED = run_report.QUEUED, run_report.RUNNING, run_report.DONE, run_report.FAILED
ALREADY, STOPPED = "already", "stopped"
LABELS = {
    WAITING: "Waiting",
    RUNNING: "Restoring",
    DONE: "Restored",
    ALREADY: "Already restored",
    FAILED: "Failed",
    STOPPED: "Stopped",
}
FINISHED = (DONE, ALREADY)
ENDED = (*FINISHED, FAILED, STOPPED)


@dataclass
class Entry:
    """One file of the queue."""

    path: Path
    size: int = 0
    state: str = WAITING
    engine: str = PROCESS_MODE
    length_s: float | None = None
    took_s: float | None = None
    error: str = ""

    def take(self, item):
        """What the child reports of it."""
        self.state, self.error = item["state"], item.get("error", "")
        self.length_s, self.took_s = item.get("length_s"), item.get("took_s")

    @property
    def output(self):
        """Where the restored file goes: beside its source."""
        suffix = OUTPUT_SUFFIX_BY_MODE[self.engine]
        return self.path.with_name(f"{self.path.stem}{suffix}{self.path.suffix}")


@dataclass
class Added:
    """What came of adding some paths."""

    new: int = 0
    known: int = 0
    skipped: int = 0
    missing: tuple = ()

    def text(self):
        """One sentence on it."""
        parts = {
            f"Added {_files(self.new)}": self.new,
            f"{_files(self.known)} already in the list": self.known,
            f"{_files(self.skipped)} left out (not a video, or already a restored copy)": self.skipped,
            f"Not found: {', '.join(map(str, self.missing))}": self.missing,
        }
        return ". ".join(part for part, holds in parts.items() if holds) or "No video files there"


def _files(count):
    return "1 file" if count == 1 else f"{count} files"


def is_source(path):
    """A video this app restores, and not one it has written."""
    return path.suffix.lower() in EXTS and not path.stem.endswith(CLEANED_OUTPUT_SUFFIXES)


def _folder_videos(folder):
    try:
        return sorted(path for path in folder.iterdir() if is_source(path) and path.is_file())
    except OSError:
        return []


def _videos_at(path):
    """The videos `path` stands for, and how many files it held that are none."""
    if path.is_dir():
        return _folder_videos(path), 0
    return ([path], 0) if is_source(path) else ([], 1)


def _size(path):
    try:
        return path.stat().st_size
    except OSError:
        return 0


class Queue:
    """The list, in the order the files were added."""

    def __init__(self):
        self.entries = {}
        # The files the running child has and speaks for; one dropped again after it failed is a new one, for the next run.
        self.given = set()

    def __len__(self):
        return len(self.entries)

    def add(self, paths):
        """Adds every video in `paths` (files or folders); returns what came of it."""
        added = Added(missing=tuple(path for path in paths if not path.exists()))
        for path in paths:
            if path.exists():
                videos, skipped = _videos_at(path.absolute())
                added.skipped += skipped
                self._add_videos(videos, added)
        return added

    def _add_videos(self, videos, added):
        for video in videos:
            if video in self.entries and self.entries[video].state not in (FAILED, STOPPED):
                added.known += 1
            else:
                self.entries[video] = Entry(video, _size(video))
                self.given.discard(video)
                added.new += 1

    def remove(self, path):
        """Takes a file out of the list, unless the run under way will restore it; returns whether it did."""
        if not self.removable(path):
            return False
        del self.entries[path]
        self.given.discard(path)
        return True

    def removable(self, path):
        """Whether the list can let go of it: the child cannot be told to leave out a file it was given."""
        entry = self.entries.get(path)
        return entry is not None and (path not in self.given or entry.state in ENDED)

    def give(self, paths):
        """These go to the child that starts now."""
        self.given = set(paths)

    def having(self, *states):
        """The entries in any of these states."""
        return [entry for entry in self.entries.values() if entry.state in states]

    def move(self, before, after):
        """Every entry in one of the states `before` goes to `after`."""
        for entry in self.having(*before):
            entry.state = after

    def timed(self):
        """Whether a run has said how long a file plays or took."""
        return any(entry.length_s or entry.took_s for entry in self.entries.values())

    def apply(self, report):
        """Takes the states a running child reported."""
        for item in report.get("files", ()):
            path = Path(item["path"])
            if path in self.given and self.entries[path].state not in FINISHED:
                self.entries[path].take(item)
