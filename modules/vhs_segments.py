"""Pass 1's scenes: where the tape's VHS noise, damage or programme actually changes.

Fixed windows would cut a tape where nothing changed and miss the dub point between two of
them. This module reads pass 1's rows (`vhs_analysis`) as a multivariate track and cuts it
by penalised binary segmentation on a mean-change cost:

- **recording** cuts: a step in the hiss floor (four regions of the ear's 1-ERB valley level),
  the mains hum or its family, the CRT whistle, or the channel state (balance, correlation);
- **damage** cuts: a stretch where clicks or clipping rise and later fall back;
- **programme** cuts: speech, music, mixed or silence.

Each column is read in units of the smallest change that would call for other settings
(`UNITS`: 3 dB of hiss floor, `HUM_PRESENT_DB` of hum, ...). A split stands only when some
column's mean moves by at least one unit across it and its cost gain clears a BIC penalty,
so a slow drift or a steady hiss never cuts. A cut snaps to the quietest row within +-1 s,
so seams fall in gaps rather than inside words. A burst shorter than `two_pass_event_max_s`
does not make a scene: it is listed as an event.

`two_pass_segmenter: bocpd` swaps the binary segmentation for Adams & MacKay's Bayesian online change-point
detector (`bocpd_cuts`, hazard 1/`two_pass_bocpd_lambda` rows); the refinement, the snap and the local-step rule
after it are the same, so a cut still stands only on a local step at its final row.

Scenes are then clustered by their noise signature (hiss floor, hum family, whistle,
channel state), so a recording that returns later in the tape joins its earlier scenes, and
a cluster's noise print can be learned from all of them together.
"""

import json
from dataclasses import asdict, dataclass, field

import numpy as np
import scipy.ndimage

from modules.ear.hum import HUM_PRESENT_DB
from modules.vhs_analysis import ROUTES

# The cut track reads the hiss where hiss leads: speech and music fill the valleys under 3 kHz (on the Gold tapes the
# low regions moved 3-36 dB inside one recording), so only 3-8 kHz and 8 kHz up cut. The tracker's 10th percentile over
# 8 s follows a recording's floor, not its loud passages. The summary readings keep all four regions.
FLOOR_REGIONS_HZ = ((0.0, 500.0), (500.0, 3000.0), (3000.0, 8000.0), (8000.0, np.inf))
CUT_REGIONS = (2, 3)
FLOOR_SMOOTH_S = 8.0
FLOOR_PERCENTILE = 10.0
# Channel state as categories: a dead channel or an inverted pair. Raw balance follows where the voice sits (the Gold
# tapes moved 3-10 dB of it inside one recording) and never cuts.
DEAD_CHANNEL_DB = 20.0
INVERTED_CORR = -0.3
FINE_SMOOTH_S = 0.5
# How far a cut may move on the fine track: the 8 s tracker's 10th percentile shifts a step by up to 0.9 of its span.
REFINE_S = 8.0
RATE_SMOOTH_S = 2.0
SNAP_S = 1.0
MIN_SCENE_S = 2.0
MAX_SCENES = 256
BIC_WEIGHT = 2.0
# One unit per column: the smallest step that would call for other settings.
UNITS = {
    "floor": 3.0,
    "hum_db": HUM_PRESENT_DB,
    "hum_family": 1.0,
    "whistle_db": 6.0,
    "clicks": 1.0,
    "clip": 0.005,
    "balance_db": 0.5,
    "corr": 0.5,
    "route": 0.5,
}
RECORDING, DAMAGE, PROGRAMME, START = "recording", "damage", "programme", "start"
COLUMN_KIND = {
    "floor": RECORDING,
    "hum_db": RECORDING,
    "hum_family": RECORDING,
    "whistle_db": RECORDING,
    "balance_db": RECORDING,
    "corr": RECORDING,
    "clicks": DAMAGE,
    "clip": DAMAGE,
    "route": PROGRAMME,
}
CRACKLE_CLICKS_PER_S = 2.0
CLIPPED_SHARE = 0.001
DROPOUT_DROP_DB = 10.0
DROPOUT_PROGRAMME_DB = -50.0
DROPOUT_CONTEXT_S = 5.0
# A recording or programme scene shorter than twice the floor tracker's span is the tracker's own ramp across a seam:
# it joins the neighbour it is closer to. A damage scene (a burst longer than an event) stays.
TRANSITION_S = 6.0
# A cut stands only where its own kind's columns step by a unit right at its final row: the medians of the track with
# its floor tracked over `LOCAL_S`, over `LOCAL_S` on each side, skipping `LOCAL_SKIP_S` nearest the row (that
# tracker's ramp, up to 0.8 s). The whole split's mean read a slow drift (0.13-0.67 units locally) as a 1-3 unit step.
# The 8 s cut track steps about 3 s from the refined row, so read at the row it lost real seams (HT08 at 164 s,
# HT17 at 26 s, both seams of a returning recording).
LOCAL_S = 2.0
LOCAL_SKIP_S = 1.0
# A programme scene shorter than this is a route wobble or a sting, not a render group (17 synthetic fixtures cut at
# 6 s on a speech->mixed flip alone).
MIN_PROGRAMME_SCENE_S = 20.0
CLUSTER_FLOOR_DB = 3.0
# BOCPD (`two_pass_segmenter: bocpd`): each column a Gaussian of unknown mean (prior N(track mean, 4 units^2)) and a
# noise variance read from the row-to-row steps, never under 0.25 units^2 (the 8 s tracker leaves almost none); the
# 128 likeliest run lengths are kept. A start must hold the posterior's best run for `min_rows` rows to cut.
PELT, BOCPD = "pelt", "bocpd"
BOCPD_LAMBDA_ROWS = 6000.0
BOCPD_PRIOR_VAR = 4.0
BOCPD_MIN_VAR = 0.25
BOCPD_KEEP = 128
# A BOCPD row with a value that is not finite or lies past this many units (the feature track reads a few dozen at
# most) is bad: the posterior restarts after it and it never enters the prior or the noise reading, so squares cannot
# overflow and one bad row cannot poison the rest of the tape.
BOCPD_MAX_UNITS = 1.0e6


@dataclass
class Scene:
    """One stretch of tape that pass 2 renders with its own engine and settings."""

    start: int
    stop: int
    reason: str
    cluster: int = 0
    route: str = "speech"
    readings: dict = field(default_factory=dict)
    damage: dict = field(default_factory=dict)

    def seconds(self, rate):
        """`(start, stop)` in seconds."""
        return self.start / float(rate), self.stop / float(rate)


@dataclass
class Segmentation:
    """The scenes of a tape, its short events, and the rate their samples count at."""

    rate: int
    scenes: list
    events: list

    def to_json(self):
        """A JSON document of the scenes and events."""
        return json.dumps({"rate": self.rate, "scenes": [asdict(s) for s in self.scenes], "events": self.events}, indent=1)


def _rows_of(seconds, analysis):
    return max(1, int(round(seconds * analysis.rate / analysis.hop)))


def _region_floor(analysis, smooth_s=FLOOR_SMOOTH_S):
    """`(rows, 4)` mean valley dB per region, each band read at its rolling 20th percentile over `smooth_s`."""
    floor = analysis.rows["floor_db"]
    size = _rows_of(smooth_s, analysis)
    tracked = scipy.ndimage.percentile_filter(floor, FLOOR_PERCENTILE, size=(size, 1), mode="nearest")
    columns = []
    for low, high in FLOOR_REGIONS_HZ:
        sel = (analysis.centres >= low) & (analysis.centres < high)
        columns.append(tracked[:, sel].mean(axis=1) if sel.any() else np.zeros(len(floor)))
    return np.stack(columns, axis=1)


def _rate(values, analysis):
    """Per-second rate of a per-row count, averaged over `RATE_SMOOTH_S`."""
    per_second = values * analysis.rate / float(analysis.hop)
    return scipy.ndimage.uniform_filter1d(per_second, _rows_of(RATE_SMOOTH_S, analysis), mode="nearest")


def _held(values, analysis):
    """`values` read as a 2 s running median."""
    return scipy.ndimage.median_filter(values, _rows_of(RATE_SMOOTH_S, analysis), mode="nearest")


def _route_columns(analysis):
    route = analysis.rows["route"].astype(int)
    return np.stack([(route == ROUTES.index(name)).astype(float) for name in ("speech", "music", "silence")], axis=1)


def feature_track(analysis, smooth_s=FLOOR_SMOOTH_S):
    """`(matrix in units, column names)`: the track the segmentation reads (the floor tracked over `smooth_s`)."""
    rows = analysis.rows
    hum_present = rows["hum_db"] >= HUM_PRESENT_DB
    parts = [
        ("floor", _region_floor(analysis, smooth_s)[:, CUT_REGIONS]),
        ("hum_db", rows["hum_db"][:, None]),
        ("hum_family", (hum_present * (rows["hum_hz"] > 55.0))[:, None].astype(float)),
        ("whistle_db", rows["whistle_db"][:, None]),
        ("clicks", np.log1p(_rate(rows["clicks"], analysis))[:, None]),
        ("clip", scipy.ndimage.uniform_filter1d(rows["clip"], _rows_of(RATE_SMOOTH_S, analysis))[:, None]),
        ("balance_db", (np.abs(_held(rows["balance_db"], analysis)) >= DEAD_CHANNEL_DB)[:, None].astype(float)),
        ("corr", (_held(rows["corr"], analysis) <= INVERTED_CORR)[:, None].astype(float)),
        ("route", _route_columns(analysis)),
    ]
    names = [name for name, block in parts for _ in range(block.shape[1])]
    matrix = np.concatenate([block / UNITS[name] for name, block in parts], axis=1)
    return np.nan_to_num(matrix), names


def _best_split(x, min_rows):
    """`(row, gain)` of the mean-change split of `x` with the largest cost gain, or None when `x` is too short."""
    n = len(x)
    if n < 2 * min_rows:
        return None
    cumulative = np.cumsum(x, axis=0)
    total = cumulative[-1]
    k = np.arange(min_rows, n - min_rows + 1)
    left = cumulative[k - 1]
    gain = (left**2 / k[:, None] + (total - left) ** 2 / (n - k)[:, None]).sum(axis=1) - (total**2).sum() / n
    best = int(np.argmax(gain))
    return int(k[best]), float(gain[best])


def _significant(x, row, names):
    """The kind of change across `row`, or None when no column's mean moves by a unit.

    Damage names it first when a damage column moved (clicks lift every reading they fall in), then a recording
    column, then the programme.
    """
    step = np.abs(x[:row].mean(axis=0) - x[row:].mean(axis=0))
    moved = {COLUMN_KIND[name] for name, value in zip(names, step) if value >= 1.0}
    return next((kind for kind in (DAMAGE, RECORDING, PROGRAMME) if kind in moved), None)


def _split(x, offset, context, cuts):
    """Recursive binary segmentation of `x` (rows from `offset`); appends `(row, kind)` to `cuts`."""
    names, min_rows, penalty = context
    found = _best_split(x, min_rows) if len(cuts) < MAX_SCENES else None
    if found is None or found[1] <= penalty:
        return
    kind = _significant(x, found[0], names)
    if kind is None:
        return
    cuts.append((offset + found[0], kind))
    _split(x[: found[0]], offset, context, cuts)
    row = found[0]
    _split(x[row:], offset + row, context, cuts)


def _refine(row, fine, reach):
    """`row` moved to the best mean-change split of the fine track within +-`reach` rows (the floor tracker's
    percentile shifts a step by up to 0.8 of its span)."""
    lo, hi = max(0, row - reach), min(len(fine), row + reach)
    found = _best_split(fine[lo:hi], 1)
    return row if found is None else lo + found[0]


def _snap(row, level, reach):
    lo, hi = max(1, row - reach), min(len(level) - 1, row + reach + 1)
    return lo + int(np.argmin(level[lo:hi])) if hi > lo else row


def _transitional(cuts, index, count, shortest):
    """Whether the scene after cut `index` (or before the first cut, at -1) is a short recording/programme ramp."""
    start = cuts[index][0] if index >= 0 else 0
    stop = cuts[index + 1][0] if index + 1 < len(cuts) else count
    kind = cuts[index][1] if index >= 0 else cuts[0][1]
    return stop - start < shortest and kind != DAMAGE


def _drop_cut(cuts, index, x):
    """Removes the cut that joins the short scene after `index` to the neighbour it is closer to."""
    lo = cuts[index - 1][0] if index >= 1 else 0
    start = cuts[index][0]
    stop = _cut_row(cuts, index + 1, len(x))
    end = _cut_row(cuts, index + 2, len(x))
    middle = x[start:stop].mean(axis=0)
    before = _distance_to(middle, x, lo, start)
    after = _distance_to(middle, x, stop, end)
    del cuts[index if before <= after or index + 1 >= len(cuts) else index + 1]


def _cut_row(cuts, index, default):
    """The row of cut `index`, or `default` past the last cut."""
    return cuts[index][0] if index < len(cuts) else default


def _distance_to(middle, x, lo, hi):
    """The largest feature distance from `middle` to the mean of rows `[lo, hi)` (infinite when they are empty)."""
    return np.abs(middle - x[lo:hi].mean(axis=0)).max() if hi > lo else np.inf


def _first_transitional(cuts, count, shortest):
    """The first cut index (from -1) whose following scene is a short ramp, else None."""
    return next((i for i in range(-1, len(cuts)) if _transitional(cuts, i, count, shortest)), None)


def merge_transitions(cuts, x, shortest):
    """`cuts` with every short recording/programme scene joined to its closer neighbour."""
    cuts = list(cuts)
    found = 0
    while cuts and found is not None:
        found = _first_transitional(cuts, len(x), shortest)
        if found == -1:
            cuts.pop(0)
        elif found is not None:
            _drop_cut(cuts, found, x)
    return cuts


def _noise_var(x):
    """Per-column noise variance from the row-to-row steps (robust), never under `BOCPD_MIN_VAR`."""
    if len(x) < 2:
        return np.full(x.shape[1], BOCPD_MIN_VAR)
    steps = np.diff(x, axis=0)
    mad = np.median(np.abs(steps - np.median(steps, axis=0)), axis=0) / 0.6745
    return np.maximum(mad**2 / 2.0, BOCPD_MIN_VAR)


def _predictive_tables(x):
    """Per run length 0..len(x): the posterior variance, the inverse predictive variance and its log-normaliser.

    A run's posterior variance depends on its length alone, so it is read from a table, never recomputed per row.
    `x` must be a finite (rows >= 1, columns) matrix, as `map_run_starts` passes it after `_sanitised`.
    """
    if x.ndim != 2 or x.shape[0] == 0 or not np.isfinite(x).all():
        raise ValueError("_predictive_tables needs a finite 2-D matrix with at least one row")
    noise = _noise_var(x)
    post_var = 1.0 / (1.0 / BOCPD_PRIOR_VAR + np.arange(len(x) + 1.0)[:, None] / noise)
    var = post_var + noise
    return x.mean(axis=0) / BOCPD_PRIOR_VAR, 1.0 / noise, post_var, 1.0 / var, np.log(2 * np.pi * var).sum(axis=1)


def _log_predictive(row, counts, sums, tables):
    """Log predictive density of `row` under each kept run length's posterior mean."""
    prior_term, inv_noise, post_var, inv_var, log_norm = tables
    post_mean = post_var[counts] * (prior_term + sums * inv_noise)
    return -0.5 * (log_norm[counts] + ((row - post_mean) ** 2 * inv_var[counts]).sum(axis=1))


def _log_sum_exp(values):
    """log(sum(exp(values))); -inf when no value is finite (all -inf or NaN), never NaN from `top`."""
    top = np.max(values)
    if not np.isfinite(top):
        return -np.inf
    return top + np.log(np.exp(values - top).sum())


def _bocpd_step(state, row, tables, log_hazard):
    """The run-length posterior after `row`: every run grows, or a new one starts; the likeliest `BOCPD_KEEP` stay.

    The posterior is normalised before the pruning, so the kept runs' mass sums to just under one.
    """
    log_p, counts, sums = state
    joint = log_p + _log_predictive(row, counts, sums, tables)
    size = len(joint) + 1
    log_p, grown, summed = np.empty(size), np.zeros(size, dtype=np.intp), np.zeros((size, len(row)))
    log_p[0], log_p[1:] = log_hazard[0], joint - (_log_sum_exp(joint) - log_hazard[1])
    grown[1:], summed[1:] = counts + 1, sums + row
    if size > BOCPD_KEEP:
        cut = size - BOCPD_KEEP
        keep = np.argsort(-log_p, kind="stable")[: size - cut]
        return log_p[keep], grown[keep], summed[keep]
    return log_p, grown, summed


def _sanitised(x):
    """`(x, bad)`: a float copy whose bad rows (see `BOCPD_MAX_UNITS`) read the good rows' column median, and the mask."""
    x = np.array(x, dtype=float, ndmin=2)
    with np.errstate(invalid="ignore"):
        bad = ~(np.abs(x) <= BOCPD_MAX_UNITS).all(axis=1)
    fill = np.median(x[~bad], axis=0) if (~bad).any() else np.zeros(x.shape[1])
    x[bad] = fill
    return x, bad


def map_run_starts(x, hazard_rows=BOCPD_LAMBDA_ROWS):
    """Per row, the first row of the run the posterior holds likeliest after it (Adams & MacKay 2007).

    A bad row (not finite, or past `BOCPD_MAX_UNITS`) resets the posterior: its start is the next row.
    """
    hazard = 1.0 / max(float(hazard_rows), 1.0)
    log_hazard = (np.log(hazard), np.log1p(-hazard) if hazard < 1.0 else -np.inf)
    x, bad = _sanitised(x)
    if x.shape[0] == 0:
        return np.zeros(0, dtype=int)
    tables = _predictive_tables(x)
    fresh = (np.zeros(1), np.zeros(1, dtype=np.intp), np.zeros((1, x.shape[1])))
    state = fresh
    starts = np.zeros(len(x), dtype=int)
    for t, row in enumerate(x):
        state = fresh if bad[t] else _bocpd_step(state, row, tables, log_hazard)
        starts[t] = t + 1 - int(state[1][int(np.argmax(state[0]))])
    return starts


def _spaced(rows, min_rows):
    """`rows` (ascending) without a row closer than `min_rows` to the one kept before it."""
    kept = []
    for row in rows:
        if not kept or row - kept[-1] >= min_rows:
            kept.append(row)
    return kept


def _kinds(x, rows, names):
    """`[(row, kind)]` of `rows`, each judged between its neighbours; a row no column steps a unit across is dropped."""
    bounds = [0] + list(rows) + [len(x)]
    spans = [slice(lo, hi) for lo, hi in zip(bounds, bounds[2:])]
    found = [(row, _significant(x[span], row - span.start, names)) for span, row in zip(spans, rows)]
    return [(row, kind) for row, kind in found if kind is not None]


def bocpd_cuts(x, names, min_rows, hazard_rows=BOCPD_LAMBDA_ROWS):
    """`[(row, kind)]`: the run starts BOCPD holds for at least `min_rows` rows, `min_rows` apart, that step a unit.

    The steps are judged on the sanitised track, so a bad row's reset alone never cuts.
    """
    values, counts = np.unique(map_run_starts(x, hazard_rows), return_counts=True)
    held = [int(v) for v, c in zip(values, counts) if c >= min_rows and min_rows <= v <= len(x) - min_rows]
    return _kinds(_sanitised(x)[0], _spaced(held, min_rows)[: MAX_SCENES - 1], names)


def _search(x, names, min_rows, searcher):
    """The coarse cuts of `x`: `pelt` (penalised binary segmentation, every release's) or `bocpd`."""
    method, hazard_rows = searcher
    if method == BOCPD:
        return bocpd_cuts(x, names, min_rows, hazard_rows)
    cuts = []
    _split(x, 0, (names, min_rows, BIC_WEIGHT * x.shape[1] * np.log(len(x))), cuts)
    return cuts


def change_points(analysis, min_scene_s=MIN_SCENE_S, searcher=(PELT, BOCPD_LAMBDA_ROWS)):
    """`[(row, kind)]`, ascending: the scene boundaries of `analysis`, each snapped to its quietest nearby row."""
    x, names = feature_track(analysis)
    if len(x) < 2:
        return []
    cuts = _search(x, names, _rows_of(min_scene_s, analysis), searcher)
    fine, _names = feature_track(analysis, FINE_SMOOTH_S)
    level, reach, span = analysis.rows["level_db"], _rows_of(SNAP_S, analysis), _rows_of(REFINE_S, analysis)
    snapped = sorted((_snap(_refine(row, _of_kind(fine, names, kind), span), level, reach), kind) for row, kind in cuts)
    local = (_rows_of(LOCAL_S, analysis), _rows_of(LOCAL_SKIP_S, analysis))
    local_track = feature_track(analysis, LOCAL_S)[0]
    kept = [cut for cut in _unique_rows(snapped) if _steps_locally(local_track, names, cut, local)]
    kept = _long_programme(kept, len(x), _rows_of(MIN_PROGRAMME_SCENE_S, analysis))
    return merge_transitions(kept, x, _rows_of(TRANSITION_S, analysis))


def _local_step(track, row, span, skip):
    """Per-column step between the medians of `span` rows on each side of `row`, `skip` rows nearest it left out."""
    before = track[slice(max(0, row - skip - span), max(0, row - skip))]
    after = track[slice(row + skip, row + skip + span)]
    if len(before) == 0 or len(after) == 0:
        return np.zeros(track.shape[1])
    return np.abs(np.median(before, axis=0) - np.median(after, axis=0))


def _steps_locally(track, names, cut, local):
    """Whether a column of the cut's own kind steps by a unit at the cut's final row."""
    row, kind = cut
    return bool((_local_step(_of_kind(track, names, kind), row, *local) >= 1.0).any())


def _short_programme(cuts, index, count, shortest):
    """Whether programme cut `index` leaves fewer than `shortest` rows on a side."""
    row, kind = cuts[index]
    lo = cuts[index - 1][0] if index > 0 else 0
    return kind == PROGRAMME and min(row - lo, _cut_row(cuts, index + 1, count) - row) < shortest


def _long_programme(cuts, count, shortest):
    """`cuts` without the programme cuts that leave a scene shorter than `shortest` rows, dropped one at a time."""
    cuts = list(cuts)
    found = 0
    while found is not None:
        found = next((i for i in range(len(cuts)) if _short_programme(cuts, i, count, shortest)), None)
        if found is not None:
            del cuts[found]
    return cuts


def _of_kind(track, names, kind):
    """The columns of `track` that read `kind` (a damage cut refines on the damage columns alone)."""
    return track[:, [COLUMN_KIND[name] == kind for name in names]]


def _unique_rows(snapped):
    """`snapped` without the cuts that land on the row of the cut before them."""
    return [(row, kind) for i, (row, kind) in enumerate(snapped) if i == 0 or row > snapped[i - 1][0]]


def _readings(analysis, lo, hi):
    """The scene's summary readings (medians over its rows)."""
    rows = analysis.rows
    region = _region_floor(analysis)[lo:hi]
    seconds = (hi - lo) * analysis.hop / float(analysis.rate)
    return {
        "floor_db": [round(float(v), 2) for v in np.median(region, axis=0)],
        "level_db": round(float(np.median(rows["level_db"][lo:hi])), 2),
        "hum_db": round(float(np.median(rows["hum_db"][lo:hi])), 2),
        "hum_hz": float(np.median(rows["hum_hz"][lo:hi])),
        "whistle_db": round(float(np.median(rows["whistle_db"][lo:hi])), 2),
        "clicks_per_s": round(float(rows["clicks"][lo:hi].sum() / max(seconds, 1e-9)), 3),
        "clip_share": round(float(rows["clip"][lo:hi].mean()), 5),
        "balance_db": round(float(np.median(rows["balance_db"][lo:hi])), 2),
        "corr": round(float(np.median(rows["corr"][lo:hi])), 3),
        "seconds": round(seconds, 2),
    }


def _route_of(analysis, lo, hi):
    """The route most of the scene's rows read."""
    counts = np.bincount(analysis.rows["route"][lo:hi].astype(int), minlength=len(ROUTES))
    return ROUTES[int(np.argmax(counts))]


def _damage(readings, dropouts):
    return {
        "crackle": readings["clicks_per_s"] >= CRACKLE_CLICKS_PER_S,
        "clipped": readings["clip_share"] >= CLIPPED_SHARE,
        "dropouts": int(dropouts),
    }


def dropout_rows(analysis):
    """Rows whose level falls `DROPOUT_DROP_DB` under the tape's own quiet level around them.

    A pause in speech falls to the hiss and no further; a dropout loses the hiss too. The quiet level is the
    10th percentile of the row levels over `DROPOUT_CONTEXT_S`, and must sit over -50 dBFS (a tape, not digital
    silence).
    """
    level = analysis.rows["level_db"]
    quiet = scipy.ndimage.percentile_filter(level, 10.0, size=_rows_of(DROPOUT_CONTEXT_S, analysis), mode="nearest")
    return (level < quiet - DROPOUT_DROP_DB) & (quiet > DROPOUT_PROGRAMME_DB)


def _runs(mask):
    """`[(start, stop)]` of the True runs of `mask`."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return list(zip(edges[0::2].tolist(), edges[1::2].tolist()))


def events(analysis, max_s):
    """Short bursts (dropouts, click bursts) no longer than `max_s`: `[{"kind", "start", "stop"}]` in samples."""
    limit = _rows_of(max_s, analysis)
    clicks = analysis.rows["clicks"] * analysis.rate / float(analysis.hop) >= 4 * CRACKLE_CLICKS_PER_S
    found = []
    for kind, mask in (("dropout", dropout_rows(analysis)), ("clicks", clicks)):
        found += [{"kind": kind, "start": analysis.sample(a), "stop": analysis.sample(b)} for a, b in _runs(mask) if b - a <= limit]
    return sorted(found, key=lambda event: event["start"])


def _channel_state(readings):
    """`inverted`, `imbalanced` or `normal`, from a scene's channel correlation and balance."""
    if readings["corr"] <= -0.3:
        return "inverted"
    return "imbalanced" if abs(readings["balance_db"]) >= 3.0 else "normal"


def _signature(scene):
    r = scene.readings
    hum = r["hum_hz"] if r["hum_db"] >= HUM_PRESENT_DB else 0.0
    return np.asarray(r["floor_db"]), (hum, r["whistle_db"] >= UNITS["whistle_db"], _channel_state(r))


def _matching_cluster(representatives, floor, kind):
    """The first cluster of the same kind whose floors sit within `CLUSTER_FLOOR_DB`, else None."""
    return next((i for i, (f, k) in enumerate(representatives) if k == kind and np.max(np.abs(f - floor)) < CLUSTER_FLOOR_DB), None)


def cluster(scenes):
    """Numbers each scene's noise cluster in place: same hum family, whistle and channel state, floors within 3 dB."""
    representatives = []
    for scene in scenes:
        floor, kind = _signature(scene)
        match = _matching_cluster(representatives, floor, kind)
        if match is None:
            representatives.append((floor, kind))
            match = len(representatives) - 1
        scene.cluster = match
    return scenes


def _scene(analysis, bounds, kind, dropouts):
    lo, hi = bounds
    readings = _readings(analysis, lo, hi)
    damage = _damage(readings, dropouts[lo:hi].sum())
    return Scene(analysis.sample(lo), analysis.sample(hi), kind, 0, _route_of(analysis, lo, hi), readings, damage)


def segment(analysis, min_scene_s=MIN_SCENE_S, event_max_s=MIN_SCENE_S, searcher=(PELT, BOCPD_LAMBDA_ROWS)):
    """Pass 1's `Segmentation` of `analysis`: its scenes (clustered) and short events.

    `searcher` is `(two_pass_segmenter, two_pass_bocpd_lambda)`; the default is every release's search.
    """
    if analysis.count == 0:
        return Segmentation(analysis.rate, [], [])
    cuts = change_points(analysis, min_scene_s, searcher)
    bounds = [0] + [row for row, _kind in cuts] + [analysis.count]
    kinds = [START] + [kind for _row, kind in cuts]
    dropouts = dropout_rows(analysis)
    scenes = [_scene(analysis, (bounds[i], bounds[i + 1]), kinds[i], dropouts) for i in range(len(kinds))]
    return Segmentation(analysis.rate, cluster(scenes), events(analysis, event_max_s))
