"""The suppressor's settings over time (`two_pass_control_curves`): a bounded lookup on pass 1's rows.

One setting for a whole tape cannot fit a tape that joins recordings: the presets of 2026-12-02
won 2 of 23 groups, the rest blocked by guards a milder or stronger section would pass. With the
key on, the reference suppressor's `noise_bias` and `gain_floor_db` and the pause fill's depth
(`fill_db`) are read per frame from a table keyed on pass 1's class and hiss audibility:

- the class is the row's route (`vhs_analysis.ROUTES`: silence, speech, mixed, music);
- the hiss audibility is the row's hiss floor (`analysis_timeline.Timeline.hiss_db`, 3 kHz up,
  smoothed over 1 s) over the tape's loud rows (the 90th percentile of `level_db`): the loud rows
  play at the ear's critical level, so this is how loud the hiss plays beside them. It is binned
  at `AUDIBILITY_EDGES_DB` into four classes, quietest first (`two_pass_control_audibility`
  "relative", the default). With "ear" the row is classed by its hiss floor's excess over the
  threshold in quiet with the loud rows at the ear's critical level (`hiss_floor.L_CRIT_DB`,
  86.8 dB SPL for the calibrated listener), each band weighted by w(f) and smoothed like the
  pause reading (`hiss_pause.hiss_margin`), at `EAR_EDGES_DB` (0, then the Tata speech rows' tertiles):
  at -60 relative a floor still plays
  20-30 dB over the threshold at 3-8 kHz, which the ear's pause reading calls clearly audible.

Each cell holds offsets from the engine's shipped values, bounded by `BOUNDS` and the result by
`LIMITS`. The offsets are smoothed over `SMOOTH_S` on the row grid, so a setting glides between
sections rather than steps.

The table's initial values are today's shipped constants (every offset 0): a curve that is zero
over the whole file is no curve, so the output keeps its bytes until a learned table lands
(`scripts/learn_control_table.py` proposes one from the stored ear readings; a dry run only).
`scripts/tune_control_curves.py` searches it cell by cell with the ear on real tape and writes it as
`two_pass_control_table`: one line, cells `route.audibility knob=offset ...` joined by `;` (`encode_table`,
`parse_table`), the cells it leaves out at 0.
"""

import hashlib
import json

import numpy as np
import scipy.ndimage

from modules.ear import hiss_floor, hiss_pause

from .config import TWO_PASS_CONTROL_AUDIBILITY, TWO_PASS_CONTROL_TABLE
from .vhs_analysis import ROUTES

KNOBS = ("noise_bias", "gain_floor_db", "fill_db")
AUDIBILITY_EDGES_DB = (-60.0, -45.0, -30.0)
# The ear binning's edges on the excess over the threshold in quiet (dB): inaudible under 0 (under the threshold at
# the listener's level), faint 0-35, audible 35-42, loud over 42. On Tata 000-017 at 86.8 dB SPL (201,583 rows,
# 2026-12-07) the speech rows' excess reads 24.6 / 34.8 / 41.3 / 49.8 dB at its 5th / 33rd / 67th / 95th
# percentiles, so 35 and 42 are its tertiles: speech 34 / 36 / 30 % faint / audible / loud, mixed 33 / 35 / 32 %,
# music 45 / 23 / 32 %, silence 27 % inaudible and 73 % faint. The learner's 0/6/15 put 99.5 % of the rows in loud.
EAR_EDGES_DB = (0.0, 35.0, 42.0)
BINNINGS = ("relative", "ear")
AUDIBILITY_CLASSES = ("inaudible", "faint", "audible", "loud")
LOUD_PERCENTILE = 90.0
HISS_SMOOTH_S = 1.0
SMOOTH_S = 0.5
# The offsets a cell may hold, and the values a curve may reach.
BOUNDS = {"noise_bias": (-1.0, 3.0), "gain_floor_db": (-10.0, 6.0), "fill_db": (-12.0, 12.0)}
LIMITS = {"noise_bias": (0.25, 8.0), "gain_floor_db": (-40.0, -3.0), "fill_db": (0.0, 48.0)}
CELLS = tuple((route, level) for route in ROUTES for level in AUDIBILITY_CLASSES)


def default_table():
    """The shipped table: every (route, audibility) cell at offset 0 on every knob."""
    return {cell: {knob: 0.0 for knob in KNOBS} for cell in CELLS}


def bounded(table):
    """`table` with every offset clipped to `BOUNDS` and missing knobs at 0."""
    return {cell: {knob: float(np.clip(entry.get(knob, 0.0), *BOUNDS[knob])) for knob in KNOBS} for cell, entry in table.items()}


def _parse_cell(text):
    """`((route, level), {knob: offset})` from `route.level knob=offset ...`; ValueError on anything else."""
    name, *pairs = text.split()
    cell = tuple(name.split("."))
    entry = dict(pair.split("=") for pair in pairs)
    unknown = sorted(set(entry) - set(KNOBS))
    if cell not in CELLS or unknown:
        raise ValueError(f"unknown cell or knob in {text!r}")
    return cell, {knob: float(value) for knob, value in entry.items()}


def parse_table(text):
    """The table `two_pass_control_table` names, bounded: the cells it lists over the shipped table; empty is the
    shipped table. ValueError on a cell, knob or number it cannot read."""
    table = default_table()
    for part in filter(None, (piece.strip() for piece in str(text or "").split(";"))):
        cell, entry = _parse_cell(part)
        table[cell].update(entry)
    return bounded(table)


def _cell_text(cell, entry):
    """`route.level knob=offset ...` for a cell's non-zero offsets, '' when it has none."""
    moved = " ".join(f"{knob}={entry[knob]:g}" for knob in KNOBS if entry[knob])
    return f"{cell[0]}.{cell[1]} {moved}" if moved else ""


def encode_table(table):
    """The table as `two_pass_control_table`'s one line, cells in table order; '' when every offset is 0.
    `parse_table(encode_table(t))` gives back `bounded(t)` for a full table."""
    cells = bounded(table)
    texts = (_cell_text(cell, cells[cell]) for cell in CELLS if cell in cells)
    return "; ".join(text for text in texts if text)


TABLE = parse_table(TWO_PASS_CONTROL_TABLE)


BINNING = TWO_PASS_CONTROL_AUDIBILITY


def digest(table=None, binning=None):
    """A short hash of the table, for an output's name; the "ear" binning enters it (the relative one keeps its name)."""
    rows = sorted((list(cell), entry) for cell, entry in bounded(TABLE if table is None else table).items())
    if (BINNING if binning is None else binning) == "ear":
        rows.append(["binning", "ear"])
    return hashlib.sha256(json.dumps(rows).encode("utf-8")).hexdigest()[:10]


def _rows_of(seconds, timeline):
    return max(1, int(round(seconds * timeline.rate / timeline.hop)))


def finite_percentile(values, percentile):
    """`np.percentile` over the finite values only (a digital-silence row reads -inf, a failed one NaN); 0 when none
    is finite. On all-finite values it is `np.percentile` itself."""
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return np.percentile(finite, percentile) if finite.size else np.float64(0.0)


def audibility(timeline):
    """Per row, the hiss floor over the tape's loud rows in dB (smoothed over HISS_SMOOTH_S)."""
    hiss = scipy.ndimage.median_filter(timeline.hiss_db(), _rows_of(HISS_SMOOTH_S, timeline), mode="nearest")
    return hiss - finite_percentile(timeline.rows["level_db"], LOUD_PERCENTILE)


def ear_margin(timeline):
    """Per row, the hiss floor's excess over the threshold in quiet in dB, the loud rows (the 90th percentile of
    `level_db`) at `hiss_floor.L_CRIT_DB`: the max over bands of 2 kHz and up of the w(f)-weighted, band-smoothed
    level less Terhardt's threshold less 3 dB (`hiss_pause.hiss_margin`, row by row), smoothed over HISS_SMOOTH_S."""
    centres = np.asarray(timeline.centres, dtype=np.float64)
    rel = np.asarray(timeline.rows["floor_db"], dtype=np.float64) - finite_percentile(timeline.rows["level_db"], LOUD_PERCENTILE)
    rel = np.where(np.isfinite(rel), rel, np.nan)
    level = hiss_pause.smoothed(hiss_pause.weighted(rel, centres))
    bands = centres >= hiss_pause.HISS_FROM_HZ
    above = hiss_floor.L_CRIT_DB + level[:, bands] - hiss_pause.quiet_threshold(centres[bands])
    lowest = hiss_floor.L_CRIT_DB - hiss_pause.ONSET_CAP
    margin = np.max(np.where(np.isfinite(above), above, lowest), axis=1, initial=lowest)
    return scipy.ndimage.median_filter(margin, _rows_of(HISS_SMOOTH_S, timeline), mode="nearest")


def audibility_classes(timeline, binning=None):
    """Per row, the audibility class's name under `binning` ("relative" or "ear"; the configured one by default)."""
    if (BINNING if binning is None else binning) == "ear":
        values, edges = ear_margin(timeline), EAR_EDGES_DB
    else:
        values, edges = audibility(timeline), AUDIBILITY_EDGES_DB
    # A NaN row (no hiss reading) is inaudible, not loud: digitize puts NaN past every edge.
    return np.asarray(AUDIBILITY_CLASSES)[np.digitize(np.nan_to_num(values, nan=-np.inf), edges)]


def offset_rows(timeline, knob, table=None):
    """Per row, `knob`'s bounded offset from the table, smoothed over SMOOTH_S; None when it is zero everywhere."""
    cells = bounded(TABLE if table is None else table)
    # A table with no offset on `knob` reads no row: the binning (the ear's included) costs nothing at the zero table.
    raw = _raw_offsets(timeline, knob, cells) if _moves(cells, knob) else np.zeros(0)
    if not np.any(raw):
        return None
    return scipy.ndimage.uniform_filter1d(raw, _rows_of(SMOOTH_S, timeline), mode="nearest")


def _moves(cells, knob):
    """Whether any cell holds an offset on `knob`."""
    return any(entry[knob] for entry in cells.values())


def _raw_offsets(timeline, knob, cells):
    """Per row, the offset `cells` holds for `knob` at the row's route and audibility class (0 off the table)."""
    keys = zip(timeline.routes(), audibility_classes(timeline))
    return np.asarray([cells.get((route, level), {}).get(knob, 0.0) for route, level in keys], dtype=np.float64)


def curve(timeline, rows, knob, base, table=None):
    """`knob` per frame at `rows` (pass 1 rows): `base` plus the table's offset, within LIMITS; None when the table
    holds no offset for it on this tape (the shipped constant, byte for byte)."""
    offsets = offset_rows(timeline, knob, table)
    if offsets is None:
        return None
    return np.clip(base + offsets[np.asarray(rows)], *LIMITS[knob])


def suppressor_curves(timeline, rows, settings, table=None):
    """`{"noise_bias": per frame or None, "gain_floor_db": per frame or None}` for the reference suppressor."""
    return {knob: curve(timeline, rows, knob, float(settings[knob]), table) for knob in ("noise_bias", "gain_floor_db")}


def fill_curve(timeline, seconds, fill_db, table=None):
    """The pause fill's depth per pause-floor frame (their times in seconds); None when the table leaves it at
    `fill_db` everywhere."""
    return curve(timeline, timeline.rows_at(seconds), "fill_db", float(fill_db), table)
