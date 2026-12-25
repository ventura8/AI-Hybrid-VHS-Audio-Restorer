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
  pause reading (`hiss_pause.hiss_margin`), at `EAR_EDGES_DB` (0, then the Gold speech rows' tertiles):
  at -60 relative a floor still plays
  20-30 dB over the threshold at 3-8 kHz, which the ear's pause reading calls clearly audible.

Each cell holds offsets from the engine's shipped values, bounded by `BOUNDS` and the result by
`LIMITS`. The offsets are smoothed over `SMOOTH_S` on the row grid, so a setting glides between
sections rather than steps. A render that joins tape pieces which are not next to each other jumps
rows at each join, so there the per-frame offsets are ramped again on the render's own frames
(`RAMP_S`, a raised-cosine ramp like the tracked print's) within RAMP_S of each join, handed back
to the unramped curve on a raised cosine: no frame steps further than the ramp allows, and a
plateau away from a join keeps its value. A render of one contiguous piece keeps the row-grid curve byte for byte.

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
from .control_table import (
    AUDIBILITY_CLASSES,
    BOUNDS,
    CELLS,
    KNOBS,
    ROUTES,
    bounded,
    calculation_stamp,
    default_table,
    encode_table,
    parse_table,
)
from .vhs_analysis import EPS as ANALYSIS_EPS

# The table's grammar lives in `control_table` (config.py validates the key with it); its names stay importable here.
__all__ = ["AUDIBILITY_CLASSES", "BOUNDS", "CELLS", "KNOBS", "ROUTES", "bounded", "default_table", "encode_table", "parse_table"]

AUDIBILITY_EDGES_DB = (-60.0, -45.0, -30.0)
# The ear binning's edges on the excess over the threshold in quiet (dB): inaudible under 0 (under the threshold at
# the listener's level), faint 0-35, audible 35-42, loud over 42. The upper edges came from the Gold speech
# tertiles before the conversion to band power. Recount the cells before tuning the table.
EAR_EDGES_DB = (0.0, 35.0, 42.0)
BINNINGS = ("relative", "ear")
LOUD_PERCENTILE = 90.0
HISS_SMOOTH_S = 1.0
SMOOTH_S = 0.5
# The ramp over a join between two tape pieces, on the render's frames (`reference_suppress.RAMP_S`).
RAMP_S = 0.4
# The values a curve may reach (the offsets a cell may hold are `control_table.BOUNDS`).
LIMITS = {"noise_bias": (0.25, 8.0), "gain_floor_db": (-40.0, -3.0), "fill_db": (0.0, 48.0)}


TABLE = parse_table(TWO_PASS_CONTROL_TABLE)


BINNING = TWO_PASS_CONTROL_AUDIBILITY


def digest(table=None, binning=None):
    """Hash the bounded offsets, binning and calculation for the WAV name. Zero tables keep their original names."""
    cells = bounded(TABLE if table is None else table)
    rows = sorted((list(cell), entry) for cell, entry in cells.items())
    if (BINNING if binning is None else binning) == "ear":
        rows.append(["binning", "ear"])
    rows.extend(calculation_stamp(cells))
    return hashlib.sha256(json.dumps(rows).encode("utf-8")).hexdigest()[:10]


def _rows_of(seconds, timeline):
    return max(1, int(round(seconds * timeline.rate / timeline.hop)))


def finite_percentile(values, percentile):
    """`np.percentile` over the finite values only, or 0 when none is finite."""
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return np.percentile(finite, percentile) if finite.size else np.float64(0.0)


def _loud_reference(timeline):
    """Pass 1 adds EPS before taking the log, so even a digital mute has a finite level."""
    levels = np.asarray(timeline.rows["level_db"])
    return finite_percentile(levels[levels > 10.0 * np.log10(ANALYSIS_EPS)], LOUD_PERCENTILE)


def audibility(timeline):
    """Per row, the hiss floor over the tape's loud rows in dB (smoothed over HISS_SMOOTH_S)."""
    hiss = nan_median(timeline.hiss_db(), _rows_of(HISS_SMOOTH_S, timeline))
    return hiss - _loud_reference(timeline)


def _band_offset_db(rate, centres):
    """Convert pass 1's per-bin valleys to band power on its own FFT grid, with the CRT bins excluded."""
    freqs = np.fft.rfftfreq(hiss_floor.FRAME, 1.0 / rate)
    index, layout = hiss_floor.band_layout(freqs, rate)
    if not np.array_equal(layout, centres):
        return 0.0  # A custom band layout has no known bin counts.
    counts = hiss_pause.band_counts(index, len(centres))
    return 10.0 * np.log10(np.maximum(counts, 1.0))


def ear_margin(timeline):
    """Per row, the hiss floor's excess over the threshold in quiet in dB, the loud rows (the 90th percentile of
    `level_db`) at `hiss_floor.L_CRIT_DB`: the max over bands of 2 kHz and up of the w(f)-weighted, band-smoothed
    level less Terhardt's threshold less 3 dB (`hiss_pause.hiss_margin`, row by row), smoothed over HISS_SMOOTH_S."""
    centres = np.asarray(timeline.centres, dtype=np.float64)
    rel = np.asarray(timeline.rows["floor_db"], dtype=np.float64) + _band_offset_db(timeline.rate, centres) - _loud_reference(timeline)
    rel = np.where(np.isfinite(rel), rel, np.nan)
    level = hiss_pause.smoothed(hiss_pause.weighted(rel, centres))
    bands = centres >= hiss_pause.HISS_FROM_HZ
    above = hiss_floor.L_CRIT_DB + level[:, bands] - hiss_pause.quiet_threshold(centres[bands])
    lowest = hiss_floor.L_CRIT_DB - hiss_pause.ONSET_CAP
    margin = np.max(np.where(np.isfinite(above), above, lowest), axis=1, initial=lowest)
    return nan_median(margin, _rows_of(HISS_SMOOTH_S, timeline))


def _odd(width):
    """`width` made odd (one more when even), so a median window centres on its row."""
    return width + 1 - width % 2


def odd_width(width):
    """`width` made odd (one more when even): the Hann ramps' kernel width, shared with `reference_suppress.ramp`."""
    return _odd(width)


def nan_median(values, width):
    """The running median over an odd window of `width` rows or one more, the ends held, its NaN rows left out (NaN
    where the whole window is NaN): `median_filter` would sort a NaN to one end of the window."""
    values = np.asarray(values, dtype=np.float64)
    width = _odd(width)
    if not np.isnan(values).any():
        return scipy.ndimage.median_filter(values, width, mode="nearest")
    half = width // 2
    padded = np.pad(values, half, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)
    out = np.full(len(values), np.nan)
    finite = ~np.all(np.isnan(windows), axis=1)
    out[finite] = np.nanmedian(windows[finite], axis=1)
    return out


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


def ramp(values, times):
    """`values` per frame (at `times`, seconds) with each step turned into a raised-cosine ramp RAMP_S long centred on
    it: a normalised Hann kernel of an odd width (an even one would land the ramp half a frame early), the ends held."""
    step = float(times[1] - times[0]) if len(times) > 1 else RAMP_S
    width = _odd(max(1, int(round(RAMP_S / step))))
    kernel = np.hanning(width + 2)[1:-1]
    return scipy.ndimage.convolve1d(np.asarray(values, dtype=np.float64), kernel / kernel.sum(), mode="nearest")


def _joins(timeline, times):
    """The render's seconds at which it crosses a join between two tape pieces not next to each other (the rows jump)."""
    if times is None or len(times) < 2:
        return np.zeros(0)
    pairs = zip(timeline.pieces, timeline.pieces[1:])
    joins = np.asarray([offset for (_lo, hi, _at), (lo, _hi, offset) in pairs if lo != hi], dtype=np.float64) / float(timeline.rate)
    return joins[(joins > times[0]) & (joins <= times[-1])]


def _joined(timeline, times):
    """Whether the render at `times` crosses a join between two tape pieces not next to each other."""
    return bool(_joins(timeline, times).size)


def join_weight(times, joins):
    """Per frame, how much of the ramped curve it takes: 1 within RAMP_S / 2 of a join (the ramp's own span), falling
    on a raised cosine to 0 at RAMP_S, so the hand-over to the unramped curve adds no step of its own."""
    times = np.asarray(times, dtype=np.float64)
    distance = np.min(np.abs(times[:, None] - np.asarray(joins, dtype=np.float64)[None, :]), axis=1, initial=np.inf)
    share = np.clip((distance - RAMP_S / 2) / (RAMP_S / 2), 0.0, 1.0)
    return 0.5 + 0.5 * np.cos(np.pi * share)


def glide(framed, times, joins):
    """`framed` ramped (`ramp`) only within RAMP_S of `joins`; elsewhere its values as they are, so steps inside one
    piece are not smoothed twice and short plateaus keep their value."""
    weight = join_weight(times, joins)
    return framed + weight * (ramp(framed, times) - framed)


def per_frame(timeline, offsets, rows, times=None):
    """The smoothed row `offsets` per frame: at `rows` without `times`; with `times` (the frames' render seconds)
    interpolated linearly between the row centres at each frame's tape position, so the curve glides frame by frame
    instead of stepping once per 100 ms row (the ends held)."""
    if times is None:
        return offsets[np.asarray(rows)]
    times = np.asarray(times, dtype=np.float64)
    position = timeline.tape_samples(times) / float(timeline.hop)
    low, high = _piece_rows(timeline, times)
    return np.interp(np.clip(position, low, high), np.arange(len(offsets)) + 0.5, offsets)


def _piece_rows(timeline, times):
    """Per frame (render seconds), the centres of the first and last rows of the tape piece it plays, so `per_frame`
    never reads toward a row the render does not play there (dropped tape, the far side of a cut): within its piece's
    last half row a frame holds the edge row's value."""
    # A padded STFT frame can still overlap the audio after its centre passes the end.
    last_lo, last_hi, last_offset = timeline.pieces[-1]
    position = np.minimum(times * float(timeline.rate), last_offset + last_hi - last_lo - 1)
    low = np.full(len(times), -np.inf)
    high = np.full(len(times), np.inf)
    for lo, hi, offset in timeline.pieces:
        inside = (position >= offset) & (position < offset + hi - lo)
        first, last = _raw_edges(timeline, lo, hi - 1)
        low[inside] = first // timeline.hop + 0.5
        high[inside] = last // timeline.hop + 0.5
    return low, high


def _raw_edges(timeline, first, last):
    """A piece's first and last corrected-tape samples on the raw tape, where `tape_samples` reads the frames'
    positions (through the wow warp's inverse when the tape was corrected); as they are without a warp."""
    if timeline.warp is None:
        return first, last
    first, last = timeline.warp.inverse(np.asarray([first, last], dtype=np.float64), timeline.rate)
    return first, last


def curve(timeline, rows, knob, base, table=None, times=None):
    """`knob` per frame at `rows` (pass 1 rows; the frames at `times`, seconds, when given, read between the rows by
    `per_frame`): `base` plus the table's offset, within LIMITS, ramped over RAMP_S on the frames when the render joins
    tape pieces; None when the table holds no offset for it on this tape (the shipped constant, byte for byte)."""
    offsets = offset_rows(timeline, knob, table)
    if offsets is None:
        return None
    framed = per_frame(timeline, offsets, rows, times)
    joins = _joins(timeline, times)
    if joins.size:
        framed = glide(framed, np.asarray(times, dtype=np.float64), joins)
    return np.clip(base + framed, *LIMITS[knob])


def suppressor_curves(timeline, rows, settings, table=None, times=None):
    """`{"noise_bias": per frame or None, "gain_floor_db": per frame or None}` for the reference suppressor; `times`
    (the frames' seconds) lets a joined render's curve ramp over its joins."""
    return {knob: curve(timeline, rows, knob, float(settings[knob]), table, times) for knob in ("noise_bias", "gain_floor_db")}


def fill_curve(timeline, seconds, fill_db, table=None):
    """The pause fill's depth per pause-floor frame (their times in seconds); None when the table leaves it at
    `fill_db` everywhere."""
    return curve(timeline, timeline.rows_at(seconds), "fill_db", float(fill_db), table, np.asarray(seconds, dtype=np.float64))
