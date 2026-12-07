"""Hi-Fi and linear track flips, read from pass 1's hiss floor rows (`vhs_analysis.Analysis.rows["floor_db"]`).

A VHS deck plays the Hi-Fi (AFM) track while its tracking holds and falls back to the linear (longitudinal) track when
it loses it, or a tape carries a stretch recorded on a mono deck. The linear track is band-limited near 10 kHz and its
hiss stands 20-40 dB over the Hi-Fi track's, so a flip is a sudden joint change of two readings of the valley floor:

- the bandwidth, `hf_rel_db`: the floor at 12-16 kHz over the floor at 3-8 kHz (power means, dB), which falls on a
  flip to the linear track (nothing of the tape reaches 12 kHz) and rises back on a flip to Hi-Fi;
- the noise floor, `mid_db`: the floor at 3-8 kHz, which rises on a flip to the linear track.

A step counts only when both move the opposite ways a flip moves them, by at least `BANDWIDTH_STEP_DB` and
`FLOOR_STEP_DB` between the `STEP_S` medians either side of a row: a change of programme lifts or lowers both bands
together, a dropout lowers both. A span between a flip to the linear track and the next flip back (or the tape's end;
a tape whose first flip goes to Hi-Fi starts on the linear track) is linear-only when its own median bandwidth reads
under `LINEAR_HF_REL_DB`. A tape with no flip is never marked: a band-limited Hi-Fi master and a whole linear-track
capture read alike without a step between them.
"""

from dataclasses import dataclass

import numpy as np
import scipy.ndimage

EVENT_TYPES = ("linear",)
MID_BAND_HZ = (3000.0, 8000.0)
HIGH_BAND_HZ = (12000.0, 16000.0)
SMOOTH_S = 1.0
STEP_S = 2.0
BANDWIDTH_STEP_DB = 12.0
FLOOR_STEP_DB = 8.0
LINEAR_HF_REL_DB = -12.0
EPS = 1e-20


@dataclass
class Readings:
    """Per row: the bandwidth (`hf_rel_db`) and the noise floor (`mid_db`), both 1 s medians."""

    hf_rel_db: np.ndarray
    mid_db: np.ndarray


def _band_db(floor_db, centres, band):
    """The power mean of the floor's bands whose centres lie in `band`, in dB per row; None without such a band."""
    selected = (centres >= band[0]) & (centres <= band[1])
    if not selected.any():
        return None
    return 10.0 * np.log10(np.mean(10.0 ** (floor_db[:, selected] / 10.0), axis=1) + EPS)


def readings(floor_db, centres, rows_per_s):
    """The `Readings` of pass 1's floor rows, or None when the rows hold no band at 12-16 kHz (a rate under 32 kHz)."""
    floor_db, centres = np.asarray(floor_db, dtype=np.float64), np.asarray(centres, dtype=np.float64)
    mid, high = _band_db(floor_db, centres, MID_BAND_HZ), _band_db(floor_db, centres, HIGH_BAND_HZ)
    if mid is None or high is None or not len(mid):
        return None
    size = max(1, int(round(SMOOTH_S * rows_per_s)))
    return Readings(_smooth(high - mid, size), _smooth(mid, size))


def _smooth(values, size):
    """A `size`-row running median."""
    return scipy.ndimage.median_filter(values, size, mode="nearest")


def steps(series, width):
    """Per row, the median of the `width` rows from it on less the median of the `width` rows before it."""
    padded = np.pad(np.asarray(series, dtype=np.float64), width, mode="edge")
    medians = np.median(np.lib.stride_tricks.sliding_window_view(padded, width), axis=1)
    count = len(series)
    return medians[slice(width, width + count)] - medians[:count]


def _peaks(score):
    """The row of each run of positive `score` where it peaks."""
    hot = np.concatenate([[False], score > 0.0, [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(hot))
    return [int(lo + np.argmax(score[lo:hi])) for lo, hi in zip(edges[::2], edges[1::2])]


def flips(found, rows_per_s):
    """`[(row, to_linear)]`: each joint bandwidth and floor step of `found` (`Readings`), in order."""
    width = max(1, int(round(STEP_S * rows_per_s)))
    band, floor = steps(found.hf_rel_db, width), steps(found.mid_db, width)
    down = np.minimum(-band / BANDWIDTH_STEP_DB, floor / FLOOR_STEP_DB) - 1.0
    up = np.minimum(band / BANDWIDTH_STEP_DB, -floor / FLOOR_STEP_DB) - 1.0
    marked = [(row, True) for row in _peaks(down)] + [(row, False) for row in _peaks(up)]
    return sorted(marked)


def _state_changes(marked):
    """The flips that change the track, the first one setting the state the tape starts in."""
    kept, state = [], None if not marked else not marked[0][1]
    for row, to_linear in marked:
        if to_linear != state:
            kept.append((row, to_linear))
            state = to_linear
    return kept


def spans(found, rows_per_s):
    """`[(lo, hi)]` rows (hi exclusive) of each linear-only span of `found`, none on a tape without a flip."""
    bounds, states = _pieces(_state_changes(flips(found, rows_per_s)), len(found.hf_rel_db))
    pieces = zip(bounds[:-1], bounds[1:], states)
    return [(lo, hi) for lo, hi, linear in pieces if linear and _narrow(found, lo, hi)]


def _pieces(kept, count):
    """`(bounds, states)`: the rows the track changes at, the tape's ends included, and whether each piece between two
    of them is on the linear track."""
    if not kept:
        return [0, count], [False]
    return [0] + [row for row, _to_linear in kept] + [count], [not kept[0][1]] + [to_linear for _row, to_linear in kept]


def _narrow(found, lo, hi):
    """Whether rows `[lo, hi)` read the linear track's bandwidth: their median `hf_rel_db` at most LINEAR_HF_REL_DB."""
    return hi > lo and np.median(found.hf_rel_db[lo:hi]) <= LINEAR_HF_REL_DB


def linear_rows(floor_db, centres, rows_per_s):
    """Per row, whether it lies in a linear-only span (all False when the rows cannot tell)."""
    count = len(floor_db)
    mask = np.zeros(count, dtype=bool)
    found = readings(floor_db, centres, rows_per_s) if count else None
    for lo, hi in spans(found, rows_per_s) if found is not None else ():
        mask[lo:hi] = True
    return mask


def events(floor_db, centres, rate, hop):
    """The defect map's `linear` events (`modules/defect_map.py`): each linear-only span in samples, its severity the
    span's bandwidth loss in dB (minus its median `hf_rel_db`)."""
    rows_per_s = rate / float(hop)
    found = readings(floor_db, centres, rows_per_s) if len(floor_db) else None
    if found is None:
        return []
    return [_event(found, lo, hi, hop) for lo, hi in spans(found, rows_per_s)]


def _event(found, lo, hi, hop):
    loss = -float(np.median(found.hf_rel_db[lo:hi]))
    meta = {"mid_db": float(np.median(found.mid_db[lo:hi]))}
    return {"type": "linear", "start": int(lo * hop), "end": int(hi * hop), "channel": None, "severity": loss, "meta": meta}
