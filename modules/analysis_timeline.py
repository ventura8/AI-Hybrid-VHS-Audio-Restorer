"""Pass 1's analysis on a render's own timeline, for the stages that follow the tape over time.

Two-pass renders the whole tape (the incumbent) and each group's padded scenes joined end to end
(`two_pass.write_group_source`). A stage inside such a render reads only its own files, so with
`two_pass_tracked_print`, `two_pass_control_curves` or `two_pass_scene_suppress` on, `two_pass` writes `timeline.json` into
the render's folder: where pass 1's rows (`vhs_analysis.npz`) and scenes (`vhs_segments.json`) lie,
the tape's rate, and the render file's pieces as `(lo, hi, offset)` tape samples. An enabled render
binds its expected file before cached stages can skip their reads; a stage otherwise finds it by
walking up from its own output folder (`find`), so a preset child in another process finds it too.
A one-scene tape's single pass finds the whole-tape file in the work folder itself
(`two_pass_maps.write_single_pass_timeline`). Without the file (both keys off) nothing changes.

Times are mapped in seconds, so a pre-conditioned file at another rate reads the same rows.
"""

import json
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import memory_guard, wow_warp
from .vhs_analysis import ROUTES, linear_rows

FILE_NAME = "timeline.json"
_CHILD_PATH = ContextVar("child_timeline", default=None)
# How far up from a stage's output folder the file is looked for: the incumbent's restore folder
# sits four levels under it (two_pass/incumbent/<engine>/<step dir>/<stage dir>).
MAX_LEVELS = 6
# Pass 1's hiss: its valley level averaged in power over the bands from this frequency up
# (`vhs_segments.FLOOR_REGIONS_HZ`, the regions that cut).
HISS_FROM_HZ = 3000.0
EPS = 1e-20


class TapeScene(NamedTuple):
    """One of pass 1's scenes: its first tape sample, its noise cluster and its route."""

    start: float
    cluster: int
    route: str


@dataclass
class Timeline:
    """Pass 1's rows and change points, and the render file's pieces of tape."""

    rate: int
    hop: int
    rows: dict
    centres: np.ndarray
    cuts: np.ndarray
    pieces: list
    warp: wow_warp.Warp = None
    scenes: tuple = ()

    @property
    def count(self):
        """How many rows the tape has."""
        return len(self.rows["level_db"])

    @cached_property
    def linear_mask(self):
        """Per row, whether it lies in a linear-only span (`vhs_analysis.linear_rows`: none without `floor_db`); read
        once per timeline."""
        return linear_rows(self)

    def tape_samples(self, seconds):
        """The tape sample each render time (seconds, an array) falls on, through the pieces."""
        position = np.asarray(seconds, dtype=np.float64) * self.rate
        out = np.zeros(len(position))
        for lo, hi, offset in self.pieces:
            inside = (position >= offset) & (position < offset + hi - lo)
            out[inside] = lo + position[inside] - offset
        last_lo, last_hi, last_offset = self.pieces[-1]
        beyond = position >= last_offset + last_hi - last_lo
        out[beyond] = last_hi - 1
        return out if self.warp is None else self.warp.inverse(out, self.rate)

    def rows_at(self, seconds):
        """The pass 1 row of each render time (seconds, an array)."""
        return np.clip((self.tape_samples(seconds) // self.hop).astype(np.int64), 0, max(self.count - 1, 0))

    def render_cuts(self):
        """The change points on the render's own timeline, in seconds: each scene start inside a piece and each join
        between two pieces (the tape jumps there), the render's start left out."""
        cuts = [offset for _lo, _hi, offset in self.pieces[1:]]
        for lo, hi, offset in self.pieces:
            cuts.extend(offset + cut - lo for cut in self.cuts if lo < cut < hi)
        return np.unique(np.asarray(cuts, dtype=np.float64)) / float(self.rate)

    def hiss_db(self):
        """Per row, the hiss floor in dB: the valley level averaged in power over the bands from HISS_FROM_HZ up."""
        floor = self.rows["floor_db"]
        selected = self.centres >= HISS_FROM_HZ
        if not selected.any():
            selected = np.ones(floor.shape[1], dtype=bool)
        return 10.0 * np.log10(np.mean(10.0 ** (floor[:, selected] / 10.0), axis=1) + EPS)

    def routes(self):
        """Per row, the route's name (`vhs_analysis.ROUTES`)."""
        return np.asarray(ROUTES)[np.clip(self.rows["route"].astype(int), 0, len(ROUTES) - 1)]


def write(folder, work_dir, pieces, warp=None):
    """Writes `folder/timeline.json` for a render of `pieces` (`(lo, hi, offset)` tape samples at pass 1's rate), pass
    1's files in `work_dir`; `warp`, the wow correction's time maps (`modules/wow_warp.py`) when the render reads the
    corrected tape, carries its samples back to the raw tape pass 1 read."""
    work_dir = Path(work_dir)
    document = {
        "analysis": str(work_dir / ANALYSIS_NAME),
        "segments": str(work_dir / SEGMENTS_NAME),
        "pieces": [[int(value) for value in piece] for piece in pieces],
    }
    if warp is not None:
        document["warp"] = str(warp)
    path = Path(folder) / FILE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def find(start):
    """The nearest `timeline.json` at or above `start`, within MAX_LEVELS folders; None without one."""
    folder = Path(start)
    for candidate in [folder, *list(folder.parents)[:MAX_LEVELS]]:
        path = candidate / FILE_NAME
        if path.is_file():
            return path
    return None


def _tape_scenes(segments_path, rate):
    """Pass 1's scenes in tape order, their starts in tape samples, from `vhs_segments.json` (read at `rate`)."""
    document = json.loads(Path(segments_path).read_text(encoding="utf-8"))
    scale = rate / float(document.get("rate", rate))
    return tuple(
        TapeScene(scene["start"] * scale, int(scene.get("cluster", 0)), str(scene.get("route", ""))) for scene in document["scenes"]
    )


# Pass 1's files in the job's work folder, as `write` names them; a stored path is never opened.
ANALYSIS_NAME, SEGMENTS_NAME = "vhs_analysis.npz", "vhs_segments.json"


def _read(document, base, two_pass_dir):
    """The `Timeline` a parsed `timeline.json` describes, pass 1's files read from the work folder `base` and the warp
    from the two-pass folder under it (raises when they cannot be read)."""
    with np.load(str(base / ANALYSIS_NAME), allow_pickle=False) as data:
        rows = {name[4:]: np.asarray(data[name]) for name in data.files if name.startswith("row_")}
        rate, hop, _channels = (int(value) for value in np.asarray(data["meta"]).tolist())
        centres = np.asarray(data["centres"])
    pieces = [tuple(piece) for piece in document["pieces"]]
    scenes = _tape_scenes(base / SEGMENTS_NAME, rate)
    return Timeline(rate, hop, rows, centres, _cuts(scenes), pieces, _warp(document, two_pass_dir), scenes)


def _cuts(scenes):
    """The scene starts after the first, in tape samples."""
    return np.asarray([scene.start for scene in scenes[1:]], dtype=np.float64)


def _warp(document, two_pass_dir):
    """Only an uncorrected timeline may omit the warp. Never open a path supplied by the document."""
    if not document.get("warp"):
        return None
    warp = wow_warp.load_warp(two_pass_dir)
    if warp is None:
        raise memory_guard.VanishedWorkFile(f"missing timeline warp: {two_pass_dir / wow_warp.WARP_NAME}")
    return warp


def load(path):
    """Read the timeline or return None for invalid data. Missing job files are fatal. The files sit in the job's
    work folder: beside it for the single pass, else two levels over the render folder holding it (`write`'s `work_dir`,
    `<work>/two_pass/<render>`)."""
    path = Path(path)
    try:
        where = Path(os.path.abspath(path))
        base = _work_folder(where)
        timeline = _read(json.loads(path.read_text(encoding="utf-8")), base, base / "two_pass")
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        memory_guard.reraise_unrecoverable(exc)
        return None
    return timeline if {"floor_db", "level_db"} <= set(timeline.rows) and timeline.pieces else None


def _work_folder(where):
    """A job can itself sit under a directory called two_pass. Keep looking in that job even if its rows vanished."""
    folder = where.parent
    if folder.name.startswith(memory_guard.WORK_DIR_MARKER) or folder.parent.name != "two_pass":
        return folder
    return folder if (folder / ANALYSIS_NAME).is_file() else folder.parent.parent


def _child_timeline_path(folder):
    """The timeline a group preset shares with its group, or a region keeps itself."""
    return (folder.parent if folder.name.startswith("preset_") else folder) / FILE_NAME


def _require_work_inputs(path):
    """Fail if either pass-1 input named by this job has vanished."""
    base = _work_folder(Path(os.path.abspath(path)))
    missing = next((base / name for name in (ANALYSIS_NAME, SEGMENTS_NAME) if not (base / name).is_file()), None)
    if missing is not None:
        raise memory_guard.VanishedWorkFile(f"missing timeline input: {missing}")


def _require_warp(path, document):
    """Fail if a declared wow warp has vanished."""
    warp = path.parent.parent / wow_warp.WARP_NAME
    if document.get("warp") and not warp.is_file():
        raise memory_guard.VanishedWorkFile(f"missing timeline warp: {warp}")


def _child_path(folder):
    """Check required inputs before a cached stage can skip its read."""
    path = _child_timeline_path(folder)
    if not path.is_file():
        raise memory_guard.VanishedWorkFile(f"missing child timeline: {path}")
    document = json.loads(path.read_text(encoding="utf-8"))
    _require_work_inputs(path)
    _require_warp(path, document)
    return path


def require_child_inputs(folder):
    """Validate every file a timeline-enabled child may read, including before a cached receipt is reused."""
    return _child_path(Path(folder))


@contextmanager
def render_timeline(folder, enabled):
    """Bind stage reads to this render so a lost timeline cannot fall back or silently disable tracking."""
    path = require_child_inputs(folder) if enabled else _CHILD_PATH.get()
    token = _CHILD_PATH.set(path)
    try:
        yield
    finally:
        _CHILD_PATH.reset(token)


# The child entry point names the same render-level guard.
child_timeline = render_timeline


def for_folder(start):
    """The `Timeline` for a stage writing under `start`; None when two-pass wrote none there."""
    path = _CHILD_PATH.get() or find(start)
    return None if path is None else load(path)
