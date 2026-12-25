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
under `LINEAR_HF_REL_DB`; the head span before a first flip to Hi-Fi must also read the linear track's floor, its median
`mid_db` at least `FLOOR_STEP_DB` over the next span's, whose bandwidth reads wide. Within `STEP_S` of either end the
medians read only the tape's own rows, at least `MIN_SIDE_S` of them. Of two flips the same way in a row the stronger
step stands. A row's events start at `row * hop`, where `vhs_analysis` starts the row. A tape with no flip is never
marked: a band-limited Hi-Fi master and a whole linear-track capture read alike without a step between them.
"""

from dataclasses import dataclass

import numpy as np
import scipy.ndimage

# Revision 2 includes steps exactly at the bandwidth and floor thresholds. Only capped outputs depend on it.
DETECTOR_REVISION = 2
EVENT_TYPES = ("linear",)
MID_BAND_HZ = (3000.0, 8000.0)
HIGH_BAND_HZ = (12000.0, 16000.0)
SMOOTH_S = 1.0
STEP_S = 2.0
MIN_SIDE_S = 0.5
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


def steps(series, width, min_rows=None):
    """Per row, the median of the `width` rows from it on less the median of the `width` rows before it; near an end
    each side reads only the rows the series holds, and a side with fewer than `min_rows` of them reads no step."""
    min_rows = max(1, width // 4) if min_rows is None else max(1, int(min_rows))
    padded = np.pad(np.asarray(series, dtype=np.float64), width, mode="constant", constant_values=np.nan)
    medians = _side_medians(np.lib.stride_tricks.sliding_window_view(padded, width), min_rows)
    count = len(series)
    return np.nan_to_num(medians[slice(width, width + count)] - medians[:count], nan=0.0)


def _side_medians(windows, min_rows):
    """Each window's median over its real rows, NaN where fewer than `min_rows` are real."""
    out = np.full(len(windows), np.nan)
    usable = np.sum(np.isfinite(windows), axis=1) >= min_rows
    if usable.any():
        out[usable] = np.nanmedian(windows[usable], axis=1)
    return out


def _peaks(score):
    """The row of each run of nonnegative `score` where it peaks."""
    hot = np.concatenate([[False], score >= 0.0, [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(hot))
    return [int(lo + np.argmax(score[lo:hi])) for lo, hi in zip(edges[::2], edges[1::2])]


def flips(found, rows_per_s):
    """`[(row, to_linear)]`: each joint bandwidth and floor step of `found` (`Readings`), in order."""
    return [(row, to_linear) for row, to_linear, _score in scored_flips(found, rows_per_s)]


def scored_flips(found, rows_per_s):
    """`[(row, to_linear, score)]`: `flips` with each step's strength (its peak margin over the thresholds)."""
    width = max(1, int(round(STEP_S * rows_per_s)))
    min_rows = max(1, int(round(MIN_SIDE_S * rows_per_s)))
    band, floor = steps(found.hf_rel_db, width, min_rows), steps(found.mid_db, width, min_rows)
    down = np.minimum(-band / BANDWIDTH_STEP_DB, floor / FLOOR_STEP_DB) - 1.0
    up = np.minimum(band / BANDWIDTH_STEP_DB, -floor / FLOOR_STEP_DB) - 1.0
    marked = [(row, True, float(down[row])) for row in _peaks(down)] + [(row, False, float(up[row])) for row in _peaks(up)]
    return sorted(marked)


def _state_changes(marked):
    """The flips (`(row, to_linear, score)`) that change the track as `(row, to_linear)`, the first one setting the
    state the tape starts in; of two flips the same way in a row the stronger one stands."""
    kept = []
    for flip in marked:
        _keep_stronger(kept, flip)
    return [(row, to_linear) for row, to_linear, _score in kept]


def _keep_stronger(kept, flip):
    """Append `flip` to `kept`, or let it replace the last flip when both go the same way and it is stronger."""
    if not kept or kept[-1][1] != flip[1]:
        kept.append(flip)
    elif flip[2] > kept[-1][2]:
        kept[-1] = flip


def spans(found, rows_per_s):
    """`[(lo, hi)]` rows (hi exclusive) of each linear-only span of `found`, none on a tape without a flip."""
    bounds, states = _pieces(_state_changes(scored_flips(found, rows_per_s)), len(found.hf_rel_db))
    pieces = list(zip(bounds[:-1], bounds[1:], states))
    return [(lo, hi) for index, (lo, hi, linear) in enumerate(pieces) if linear and _linear_piece(found, pieces, index)]


def _linear_piece(found, pieces, index):
    """Whether piece `index`, marked linear, reads the linear track: narrow, and for the head span also the linear
    track's floor over the wide span after it."""
    lo, hi, _linear = pieces[index]
    return _narrow(found, lo, hi) and (index > 0 or _head_floor(found, pieces))


def _head_floor(found, pieces):
    """Whether the head span's median floor stands `FLOOR_STEP_DB` over the next span's, which reads wide."""
    lo, hi = pieces[0][:2]
    after_lo, after_hi = pieces[1][:2]
    rise = np.median(found.mid_db[lo:hi]) - np.median(found.mid_db[after_lo:after_hi])
    return rise >= FLOOR_STEP_DB and not _narrow(found, after_lo, after_hi)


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
