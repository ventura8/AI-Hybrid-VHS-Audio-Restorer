"""The wow correction's time maps, so pass 1's raw-tape positions land on the corrected tape (`two_pass_wow_correct`).

Pass 1 reads the raw tape: the defect map's events and the analysis rows (`analysis_timeline`) count its samples. The
wow correction (`modules/wow_correct.py`) moves each corrected scene's samples by up to tens of ms, keeping its ends,
so every later step reads a tape whose samples sit elsewhere. `wow_correct.correct_file` saves each corrected scene's
map as its knots in `two_pass/wow_warp.npz`; here an event's raw sample is carried forward to where it plays on the
corrected tape (`Warp.forward`, `warp_map`), and a corrected-tape sample back to the raw sample a pass 1 row counts
(`Warp.inverse`). Both are the maps the resampler itself uses, so they are exact to the knots' linear interpolation;
outside the corrected scenes a sample stays where it is. Without the file (the key off, or no scene corrected) nothing
moves.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .hygiene import atomic_target

WARP_NAME = "wow_warp.npz"


@dataclass
class Warp:
    """The corrected scenes' `(start, stop, times, material)` at `rate`: input time `t` (scene samples) plays at
    `interp(t, times, material)`."""

    rate: int
    scenes: list

    def _moved(self, samples, rate, inverse):
        position = np.asarray(samples, dtype=np.float64) * (self.rate / float(rate))
        out = position.copy()
        for start, stop, times, material in self.scenes:
            inside = (position >= start) & (position < stop)
            source, target = (material, times) if inverse else (times, material)
            out[inside] = start + np.interp(position[inside] - start, source, target)
        return out * (float(rate) / self.rate)

    def forward(self, samples, rate=None):
        """Raw-tape samples (at `rate`, the warp's own by default) where they play on the corrected tape."""
        return self._moved(samples, rate or self.rate, inverse=False)

    def inverse(self, samples, rate=None):
        """Corrected-tape samples (at `rate`) back on the raw tape."""
        return self._moved(samples, rate or self.rate, inverse=True)


def save_warp(path, scenes, rate):
    """Writes the corrected scenes' knots to `path` (atomically), or removes a stale file when no scene was corrected."""
    path = Path(path)
    if not scenes:
        path.unlink(missing_ok=True)
        return None
    with atomic_target(path) as partial, open(partial, "wb") as handle:
        np.savez(handle, **_arrays(scenes, rate))
    return path


def _arrays(scenes, rate):
    """The npz arrays of `save_warp`: the scenes' bounds, their knot counts and their knots joined."""
    return {
        "rate": np.int64(rate),
        "bounds": np.asarray([scene[:2] for scene in scenes], dtype=np.int64),
        "lengths": np.asarray([len(scene[2]) for scene in scenes], dtype=np.int64),
        "times": np.concatenate([scene[2] for scene in scenes]),
        "material": np.concatenate([scene[3] for scene in scenes]),
    }


def load_warp(folder):
    """The `Warp` saved in `folder` (the two-pass folder), or None without one."""
    path = Path(folder) / WARP_NAME
    if not path.is_file():
        return None
    with np.load(str(path), allow_pickle=False) as data:
        cuts = np.cumsum(data["lengths"])[:-1]
        times, material = np.split(data["times"], cuts), np.split(data["material"], cuts)
        scenes = [(int(lo), int(hi), t, m) for (lo, hi), t, m in zip(data["bounds"], times, material)]
        return Warp(int(data["rate"]), scenes)


def warp_map(defect_map, warp):
    """`defect_map` with every event's `[start, end)` carried onto the corrected tape (start floored, end ceiled, so
    the span still covers the event); the map itself when there is no warp or no map."""
    if warp is None or not _has_events(defect_map):
        return defect_map
    rate = int(defect_map.get("sample_rate") or warp.rate)
    events = [_warped(event, warp, rate) for event in defect_map["events"]]
    return {**defect_map, "events": events}


def _has_events(defect_map):
    return isinstance(defect_map, dict) and isinstance(defect_map.get("events"), list)


def _warped(event, warp, rate):
    if not isinstance(event, dict) or not isinstance(event.get("start"), int) or not isinstance(event.get("end"), int):
        return event
    start, end = warp.forward([event["start"], event["end"]], rate)
    return {**event, "start": int(np.floor(start)), "end": int(np.ceil(end))}
