"""Repair at each event of the defect map, sized from its severity (`two_pass_defect_repair`, off).

APL's gated repair stages run on the whole file once its scan flags a defect, so a tape with
one click burst has every sample of it put through decrackle. With the key on, two-pass hands
each group the tape's defect map (`strategy["defect_map"]`, the contract of
`modules/defect_map.py`), and the click,
crackle, clip and dropout stages run here instead, on each event only:

- a click or a dropout up to `BURG_GAP_MAX_S` (80 ms) is refilled by gap-wise Janssen with a
  Burg model (Mokry & Rajmic 2024: order up to 2048, 4096 samples of context either side,
  ahead of A-SPAIN over 10-80 ms), three passes, each refitting the model on the context with
  the gap's last estimate and solving the gap's normal equations (a Toeplitz system); a gap of
  `LSAR_MAX_SAMPLES` or fewer keeps the one-model LSAR, which read better there; a gap past
  80 ms, where AR starts to fail, takes LSAR at twice the order, solved banded. Where the
  file's edge leaves no room either side, the side that has audio continues it by AR synthesis
  (its free response plus its model driven by noise at its residual level);
- inside a crackle span the declick runs with its threshold lowered by the event's severity
  (from `impulse_repair.DEFAULT_THRESHOLD`, the global stage's 7, down to 4); outside it the
  threshold is never lowered, the trade-off CEDAR documents;
- declip runs only on the clipped runs of a clip event: each run is interpolated and then held
  at or beyond the clip level with its original sign. The declipping literature (SPADE and
  the Zaviska survey) covers digital clipping only; VHS AGC and tape saturation clip in the
  analog domain, low-passed before the A/D, which the survey says needs other methods, so the
  repair stays confined to the detected runs.

The severity (each kind's raw reading on 0-1, `SEVERITY_SCALES`) sets the Burg order (512 to 2048) and the LSAR
order (48 to 96). Each repair reads a read-only
margin around its event for context and writes only the event's own samples: every sample outside the
events keeps its value exactly, and an event list with no repairable event leaves the file as
it came. The other kinds (buzz, hum, whistle, wow) belong to the notches and dewow and pass
through untouched.

`two_pass_repair_before_print` (off) hands the reference suppressor and the hiss gate the
event-repaired source, so clicks and crackle stay out of the quantile print and the hiss
readings (`print_source`).
"""

import functools
import json
from pathlib import Path

import numpy as np
import scipy.linalg
import scipy.signal
import soundfile as sf

from . import config as cfg
from . import defect_impulses, defect_levels, event_plan, gap_similarity, gap_solve, impulse_repair, split_reach, track_flip, wav_blocks
from .azimuth_shift import shift_map
from .hygiene import atomic_target
from .utils import log_msg

DEFECT_MAP_NAME = "defect_map.json"
# Version 2 added the "pump" event; the fields every reader uses are unchanged, so both are read.
MAP_VERSION = 2
MAP_VERSIONS = (1, 2)
# The defect map's digest without the linear detector's constants (`defect_map._map`), with the linear cap on.
REPAIR_SETTINGS = "repair_settings"
REPAIR_KINDS = frozenset({"click", "crackle", "clip", "dropout"})
# A clip run this long or shorter is interpolated.
AR_GAP_MAX_S = 0.020
# The context read either side of an event: at least this, and at least the event's own length.
CONTEXT_MIN_SAMPLES = 4096
# A crackle span reads at most this either side (else its own length, which tripled a long run's window), and one
# longer than `CRACKLE_BLOCK_S` is declicked block by block: the pass-1 map joins crackle runs without a bound.
CRACKLE_CONTEXT_S = 0.5
CRACKLE_BLOCK_S = 60.0
# The LSAR order at severity 0 and 1 (gaps of `LSAR_MAX_SAMPLES` or fewer, past `BURG_GAP_MAX_S`, clip runs). On a
# 10 ms gap in two partials over a -40 dB floor, three LSAR passes left the error +1.4 dB against the gap's own
# energy at order 16 (no repair), -16.8 at 32, -26.4 at 48 and -26.5 at 96.
AR_ORDER_MIN = 48
AR_ORDER_MAX = 96
# A gap past `BURG_GAP_MAX_S` takes this many times the LSAR order: on a 100 ms gap in the two partials the error read
# -0.8 dB at order 32, -21.8 at 48, -24.3 at 64 and -26.5 at 96.
LONG_ORDER_SCALE = 2
# Gap-wise Burg Janssen (Mokry & Rajmic 2024, arXiv 2403.04433): every gap over `LSAR_MAX_SAMPLES` up to 80 ms, the
# Burg order from `BURG_ORDER_MIN` at severity 0 to `BURG_ORDER_MAX` at 1 (the paper's best; 3072 gave nothing more),
# fitted on `BURG_CONTEXT` samples either side. Measured 2026-12-02 at 48 kHz (error against the gap's own energy,
# LSAR at order 72 / Burg Janssen at 1280, three passes): on a 220 Hz voice with 5 Hz vibrato and seven harmonics,
# 64 samples -18.0 / -29.8 dB, 480 -1.3 / about -29, 3840 -4.3 / about -17; on band-limited noise with a hiss floor
# 16-64 samples 1-4 dB in Burg's favour; at 8 samples or fewer LSAR read 1-3 dB better on every signal, so it keeps
# those. Burg Janssen takes about 0.1 s per short gap and 2-10 s per 80 ms gap.
LSAR_MAX_SAMPLES = 8
BURG_GAP_MAX_S = 0.080
BURG_ORDER_MIN = 512
BURG_ORDER_MAX = 2048
BURG_CONTEXT = 4096
DEFAULT_SEVERITY = 0.5
# The defect map writes each kind's severity in its detector's own unit (`defect_impulses`, `defect_levels`); the repair
# reads it on 0-1 from `(low, high, logarithmic)`, `low` the detector's own threshold, so the weakest event it can map
# repairs at severity 0 and only a clearly heavier one reaches 1 (before 2026-12-03 every raw reading clamped to 1):
# - click: AR prediction error over its local sigma, detected from `CLICK_THRESHOLD` (10, the K of the abs(d) > K
#   sigma rule, VERIFIED.md); 30 sigma is 1 (2026-12-03: on 41 IA clips and the four Tata tapes the click
#   severities ran p95 22.9 sigma, max 71, so the former 100 sigma top left the upper 60% of the log scale unused);
# - crackle: impulses per second, mapped from `CRACKLE_MIN_PER_S` (2, pass 1's crackle rate); 12 a second is 1
#   (the same maps held crackle spans at 2-14 a second, so the former 20 a second never reached 1);
# - clip: the overshoot in dB past the ceiling, from `CLIP_MIN_DEPTH_DB` (0.05); 6 dB, a waveform cut to half its
#   height, is 1;
# - dropout: the quiet level over the hole in dB, from `DROPOUT_DEPTH_DB` (20); 60 dB, a hole at the -90 dBFS mute
#   floor under a -30 dBFS hiss, is 1 (kept: the same maps read dropouts bimodal, real mutes saturating);
# clip keeps its scale: too few clip events on those maps to judge it.
SEVERITY_SCALES = {
    "click": (defect_impulses.CLICK_THRESHOLD, 3.0 * defect_impulses.CLICK_THRESHOLD, True),
    "crackle": (defect_impulses.CRACKLE_MIN_PER_S, 6.0 * defect_impulses.CRACKLE_MIN_PER_S, True),
    "clip": (defect_levels.CLIP_MIN_DEPTH_DB, 6.0, False),
    "dropout": (defect_levels.DROPOUT_DEPTH_DB, 60.0, False),
}
JANSSEN_ITERATIONS = 3
# The kernels live in `gap_solve`; their names stay here for the callers that read them from this module.
burg, burg_segments, burg_masked = gap_solve.burg, gap_solve.burg_segments, gap_solve.burg_masked
toeplitz_lsar, band_solve = gap_solve.toeplitz_lsar, gap_solve.band_solve
# The declick threshold inside a crackle span, in robust residual scales: the global stage's at
# severity 0, this at severity 1.
CRACKLE_THRESHOLD_MIN = 4.0
# The longest impulse refilled inside a crackle span: the pop stage's 160 samples at 44.1 kHz.
CRACKLE_MAX_SPAN_S = impulse_repair.MAX_SPAN_SAMPLES / 44100.0
# A sample of a clip event at or above this share of the event's peak is a clipped sample.
CLIP_LEVEL_SHARE = 0.995
CLIP_MIN_LEVEL = 1e-4


def load_map(source):
    """The defect map `source` holds (a dict), or None when there is none or it is malformed. A strategy is data
    read from a file, so a path in it is never opened here: `read_map` reads the map its folder keeps."""
    return source if _well_formed(source) else None


def read_map(folder):
    """The defect map `folder` keeps in `defect_map.json`, or None when there is none or it is malformed."""
    return load_map(_read(Path(folder) / DEFECT_MAP_NAME))


def _well_formed(document):
    if not isinstance(document, dict) or document.get("version") not in MAP_VERSIONS:
        return False
    return isinstance(document.get("events"), list) and _positive_rate(document)


def _read(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _positive_rate(document):
    rate = document.get("sample_rate")
    return isinstance(rate, int) and not isinstance(rate, bool) and rate > 0


def has_spans(defect_map):
    """Whether `defect_map` (a dict or a path) is well formed and lists an event with a non-empty sample range, a click
    `two_pass_repair_audible_only` leaves alone not counted."""
    defect_map = load_map(defect_map)
    return defect_map is not None and any(_listed_defect(event) for event in defect_map["events"])


def _listed_defect(event):
    """Whether `event` has a span, is not a click left alone, and is a defect (a `linear` track span is not)."""
    return spanned(event) and not skipped_inaudible(event) and event.get("type") not in track_flip.EVENT_TYPES


def repair_events(defect_map):
    """The events of `defect_map` this module repairs: a repairable kind with a non-empty range."""
    events = (defect_map or {}).get("events") or ()
    return [event for event in events if _repairable(event)]


def _repairable(event):
    return spanned_of_kind(event, REPAIR_KINDS) and not skipped_inaudible(event)


def skipped_inaudible(event):
    """Whether `two_pass_repair_audible_only` leaves `event` alone: a click whose meta reads it inaudible.

    `defect_impulses` sets `meta["audible"]` from `defect_audibility.click_nmr_db`; a click without the flag (no
    audibility read) is repaired, as is every other kind.
    """
    if not cfg.TWO_PASS_REPAIR_AUDIBLE_ONLY or event.get("type") != "click":
        return False
    meta = event.get("meta")
    return isinstance(meta, dict) and meta.get("audible") is False


def spanned(event):
    """Whether `event` is a dict with a non-empty integer sample range."""
    if not isinstance(event, dict):
        return False
    start, end = event.get("start"), event.get("end")
    return isinstance(start, int) and isinstance(end, int) and 0 <= start < end


def spanned_of_kind(event, kinds):
    """Whether `event` has a span and one of `kinds`."""
    return spanned(event) and event.get("type") in kinds


def active_map(strategy):
    """The strategy's defect map when it lists an event of a repair kind, else None (every repair stage then runs as today).

    A map whose only such events are clicks `two_pass_repair_audible_only` leaves alone stays active: nothing needs a
    repair, so the event stages repair nothing, rather than None widening them to the whole file. With the key off
    this is exactly "lists a repairable event".

    Two-pass puts the map into a group's strategy only with `two_pass_defect_repair` on (`two_pass._scanned`), so the
    key reaches the cached chain through the strategy, which the stage cache keys, and is never read here.
    """
    defect_map = strategy_map(strategy)
    events = (defect_map or {}).get("events") or ()
    return defect_map if any(spanned_of_kind(event, REPAIR_KINDS) for event in events) else None


def strategy_map(strategy):
    """The strategy's defect map on the pre-conditioned audio the repairs read: each channel's events moved by the
    azimuth delay applied to it (`azimuth_shift.shift_map`); None without a well-formed map."""
    if not isinstance(strategy, dict):
        return None
    return shift_map(load_map(strategy.get("defect_map")), strategy)


def group_map(defect_map, pieces, rate, kinds=REPAIR_KINDS):
    """`defect_map` in a two-pass group file's own timeline at `rate`; `pieces` are the group's `(lo, hi, offset)`.

    An event of one of `kinds` (any type with a span: the repair kinds here, buzz and hum for `apl_chain.defect_repairs`;
    each consumer filters its own) is clipped to each piece it overlaps (listed once per piece). None without a usable
    map.
    """
    defect_map = load_map(defect_map)
    if defect_map is None:
        return None
    ratio = rate / float(defect_map["sample_rate"])
    events = _of_kinds(defect_map, kinds)
    mapped = [_in_piece(event, ratio, piece) for piece in pieces for event in events]
    events = sorted(filter(None, mapped), key=lambda event: event["start"])
    return {**_repair_settings(defect_map, kinds), "sample_rate": int(rate), "events": events}


def _repair_settings(defect_map, kinds):
    """`defect_map` without its `repair_settings`; with no `linear` kind among `kinds`, its `settings` replaced by them
    (the digest without the linear detector's constants), so the cap's toggle leaves the group map as it was."""
    document = dict(defect_map)
    repair = document.pop(REPAIR_SETTINGS, None)
    if repair is not None and not set(kinds) & set(track_flip.EVENT_TYPES):
        document["settings"] = repair
    return document


def _of_kinds(defect_map, kinds):
    """The map's spanned events whose type is one of `kinds`, in order."""
    return [event for event in defect_map["events"] if spanned_of_kind(event, kinds)]


def _in_piece(event, ratio, piece):
    lo, hi, offset = piece
    start, end = max(int(event["start"] * ratio), lo), min(int(np.ceil(event["end"] * ratio)), hi)
    if end <= start:
        return None
    return {**event, "start": offset + start - lo, "end": offset + end - lo}


def severity_of(event):
    """The event's severity on 0-1: the map's raw reading placed on its kind's `SEVERITY_SCALES` (a kind without one
    is read as 0-1 already), clamped; `DEFAULT_SEVERITY` when it is missing or not a number."""
    value = event.get("severity", DEFAULT_SEVERITY)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        return DEFAULT_SEVERITY
    scale = SEVERITY_SCALES.get(event.get("type"))
    if scale is not None:
        value = _on_scale(float(value), *scale)
    return float(min(max(value, 0.0), 1.0))


def _on_scale(value, low, high, logarithmic):
    """`value`'s place between `low` (0) and `high` (1), on a log axis when `logarithmic`; a non-positive value on a
    log axis is 0."""
    if logarithmic:
        return float(np.log(value / low) / np.log(high / low)) if value > 0.0 else 0.0
    return (value - low) / (high - low)


def ar_order(severity):
    """The AR model order for a severity: `AR_ORDER_MIN` at 0, `AR_ORDER_MAX` at 1."""
    return int(round(AR_ORDER_MIN + severity * (AR_ORDER_MAX - AR_ORDER_MIN)))


def crackle_threshold(severity):
    """The declick threshold inside a crackle span: the global stage's at severity 0, `CRACKLE_THRESHOLD_MIN` at 1."""
    return impulse_repair.DEFAULT_THRESHOLD - severity * (impulse_repair.DEFAULT_THRESHOLD - CRACKLE_THRESHOLD_MIN)


def _coefficients(samples, order):
    """AR coefficients on `samples`, or None when they are too short or silent to model."""
    if len(samples) < 4 * order or float(np.max(np.abs(samples))) < 1e-9:
        return None
    return impulse_repair._ar_coefficients(samples, order)


def lsar(window, start, stop, coefficients):
    """Refills `window[start:stop]` by least-squares AR interpolation (Janssen), in place; False without room.

    The normal matrix of a contiguous gap with every prediction row present is the banded Toeplitz of the
    coefficients' own autocorrelation, so a gap of any length is solved in O(gap x order^2) by a banded Cholesky;
    on a gap the dense solver of `impulse_repair` can hold the two agree to 1e-5.
    """
    order = len(coefficients) - 1
    if start < order or stop + order > len(window):
        return False
    lags = gap_solve.lags_of(coefficients)
    known = window[slice(start - order, stop + order)].copy()
    known[slice(order, order + stop - start)] = 0.0
    rhs = -np.convolve(known, np.concatenate([lags[:0:-1], lags]), "valid")
    try:
        window[start:stop] = scipy.linalg.solveh_banded(_banded(lags, stop - start), rhs)
    except (np.linalg.LinAlgError, ValueError):
        return False
    return True


def _banded(lags, count):
    """The `count`-square symmetric banded Toeplitz of `lags`, in `solveh_banded`'s upper form."""
    order = len(lags) - 1
    banded = np.zeros((order + 1, count))
    for lag in range(order + 1):
        banded[order - lag, lag:] = lags[lag]
    return banded


def interpolate(window, start, stop, order, exclude=None):
    """Refills `window[start:stop]` by Janssen's iterated LSAR; False when it cannot.

    The first model is fitted either side of the gap; each of the `JANSSEN_ITERATIONS - 1` further passes refits it on
    the window with the gap filled and solves again, as cathar's `inpaint` does (3 passes). `exclude`, a boolean mask
    over the window, keeps other damaged samples (a clip event's other clipped runs) out of every fit.
    """
    keep = np.ones(len(window), dtype=bool) if exclude is None else ~np.asarray(exclude, dtype=bool)
    gap = keep.copy()
    gap[start:stop] = False
    coefficients = _coefficients(window[gap], order)
    if coefficients is None or not gap_solve.solve(window, (start, stop), coefficients, exclude, lsar):
        return False
    for _ in range(JANSSEN_ITERATIONS - 1):
        gap_solve.solve(window, (start, stop), impulse_repair._ar_coefficients(window[keep], order), exclude, lsar)
    return True


def _within(exclude, low, high):
    """`exclude[low:high]` as a boolean mask, or None without one."""
    return None if exclude is None else np.asarray(exclude, dtype=bool)[low:high]


def burg_order(severity):
    """The Burg Janssen order for a severity: `BURG_ORDER_MIN` at 0, `BURG_ORDER_MAX` at 1."""
    return int(round(BURG_ORDER_MIN + severity * (BURG_ORDER_MAX - BURG_ORDER_MIN)))


def burg_janssen(window, start, stop, severity, exclude=None):
    """Refills `window[start:stop]` by gap-wise Janssen on a Burg model over `BURG_CONTEXT` either side; False when the
    context cannot hold the lowest order. The order is capped by the context the window has on each side. The first
    model is fitted on the two reliable runs either side (`burg_segments`), never on the gap zeroed; each later pass
    refits it on the segment with the gap filled. `exclude`, a boolean mask over the window, marks other damage not
    yet repaired: it is left out of every fit and solved as unknown (`_solve`), never read as known. A first solve
    `gap_solve.solve` rejects (a blown-up fill) returns False, so the next fill is tried."""
    low, high = max(0, start - BURG_CONTEXT), min(len(window), stop + BURG_CONTEXT)
    order = min(burg_order(severity), start - low, high - stop)
    segment = window[low:high].copy()
    if order < AR_ORDER_MIN or float(np.max(np.abs(segment))) < 1e-9:
        return False
    gap = slice(start - low, stop - low)
    damaged = _within(exclude, low, high)
    first = gap_solve.first_fit(segment, gap, damaged, order)
    segment[gap] = 0.0
    if not _janssen_passes(segment, (gap.start, gap.stop), first, damaged):
        return False
    window[start:stop] = segment[gap]
    return True


def _janssen_passes(segment, span, first, damaged):
    """Janssen's passes on `segment` from the model `first`; False when the first solve fails or is rejected."""
    order = len(first) - 1
    try:
        if not gap_solve.solve(segment, span, first, damaged, gap_solve.toeplitz):
            return False
        for _ in range(JANSSEN_ITERATIONS - 1):
            gap_solve.solve(segment, span, gap_solve.refit(segment, order, damaged), damaged, gap_solve.toeplitz)
    except (np.linalg.LinAlgError, ValueError):
        return False
    return True


def _continuation(past, count, order, rng):
    """`(coherent, noise)`: `count` samples continuing `past` by its AR model, its free response and the model driven
    by noise at `past`'s residual level; None when `past` cannot be modelled."""
    coefficients = _coefficients(past, order)
    if coefficients is None:
        return None
    sigma = float(np.std(scipy.signal.lfilter(coefficients, [1.0], past)[order:]))
    initial = scipy.signal.lfiltic([1.0], coefficients, y=past[::-1][:order])
    coherent, _ = scipy.signal.lfilter([1.0], coefficients, np.zeros(count), zi=initial)
    return coherent, scipy.signal.lfilter([1.0], coefficients, rng.standard_normal(count) * sigma)


def synthesise(window, start, stop, order, seed):
    """Refills `window[start:stop]` from both sides' AR continuations; False when neither side can be modelled.

    The free responses (the programme carried on) meet in a linear crossfade, as coherent signals do; the noise parts
    (the floor, so a long hole is not left quiet) at equal power, as uncorrelated ones do.
    """
    count = stop - start
    rng = np.random.default_rng(seed)
    forward = _continuation(window[:start], count, order, rng)
    backward = _continuation(window[stop:][::-1], count, order, rng)
    if forward is None and backward is None:
        return False
    window[start:stop] = _joined(forward, _reversed(backward), count)
    return True


def _reversed(parts):
    return None if parts is None else tuple(part[::-1] for part in parts)


def _joined(forward, backward, count):
    if backward is None:
        return forward[0] + forward[1]
    if forward is None:
        return backward[0] + backward[1]
    ramp = (np.arange(count) + 0.5) / count
    angle = 0.5 * np.pi * ramp
    return forward[0] * (1.0 - ramp) + backward[0] * ramp + forward[1] * np.cos(angle) + backward[1] * np.sin(angle)


def gap_order(severity, count, rate):
    """The LSAR order for a gap of `count` samples: `ar_order` up to `BURG_GAP_MAX_S`, `LONG_ORDER_SCALE` times it
    beyond."""
    order = ar_order(severity)
    return order * LONG_ORDER_SCALE if count > BURG_GAP_MAX_S * rate else order


def _refilled(window, start, stop, severity, rate, exclude=None):
    """Burg Janssen for a gap over `LSAR_MAX_SAMPLES` up to `BURG_GAP_MAX_S`, LSAR otherwise; False when neither has
    room. `exclude` marks other damage not yet repaired, kept out of the fits and never read as known."""
    count = stop - start
    if LSAR_MAX_SAMPLES < count <= BURG_GAP_MAX_S * rate and burg_janssen(window, start, stop, severity, exclude):
        return True
    return interpolate(window, start, stop, gap_order(severity, count, rate), exclude)


def fill_gap(window, start, stop, severity, rate, pick=None, exclude=None):
    """A click or dropout refilled (`_refilled`, `exclude` the other damage not yet repaired); AR synthesis from the
    side that has audio where neither has room; a gap past `BURG_GAP_MAX_S` then takes the best-matching stretch of the
    recording with `two_pass_gap_similarity` on."""
    filled = _refilled(window, start, stop, severity, rate, exclude) or synthesise(
        window, start, stop, gap_order(severity, stop - start, rate), seed=start + stop
    )
    return _copied(window, start, stop, rate, pick) or filled


def long_gap(count, rate):
    """True for a gap the similarity copy takes: `two_pass_gap_similarity` on and the gap past `BURG_GAP_MAX_S`."""
    return cfg.TWO_PASS_GAP_SIMILARITY and count > BURG_GAP_MAX_S * rate


def _copied(window, start, stop, rate, pick=None):
    """The similarity copy over a long gap (`long_gap`) from the candidate `pick(window)` names, `(start, level)` with
    `level` the spans `gap_similarity.copy_from` reads its gain on (the window's own best when `pick` is None); False
    otherwise, leaving the AR fill as it is."""
    if pick is None and not long_gap(stop - start, rate):
        return False
    best, level = pick(window) if pick is not None else (gap_similarity.best_start(window, start, stop, rate), None)
    return gap_similarity.copy_from(window, start, stop, rate, best, level)


def declick(window, start, stop, severity, rate):
    """The impulses inside a crackle span refilled, found at the threshold the severity lowers; True when any was.

    One model is fitted on the whole window and each impulse refilled by one LSAR pass on it: a crackle span holds
    hundreds of impulses, and refitting per impulse would cost a model per click.
    """
    residual, scale = impulse_repair._residual(window)
    mask = np.zeros(len(window), dtype=bool)
    mask[start:stop] = np.abs(residual[start:stop]) > crackle_threshold(severity) * scale[start:stop]
    spans = impulse_repair._merged(impulse_repair._spans(mask), impulse_repair.MERGE_SAMPLES)
    guard, longest = impulse_repair.GUARD_SAMPLES, CRACKLE_MAX_SPAN_S * rate
    bounded = [(max(start, lo - guard), min(stop, hi + guard)) for lo, hi in spans]
    coefficients = _coefficients(window, ar_order(severity))
    if coefficients is None:
        return False
    return sum(bool(hi - lo <= longest and lsar(window, lo, hi, coefficients)) for lo, hi in bounded) > 0


def clip_levels(original):
    """`(positive, negative)`: each polarity's own ceiling in a clip event (its extreme, as a magnitude). A VHS AGC or
    a DC offset clips the two sides at different levels, and one level for both missed the lower side's runs."""
    return float(max(np.max(original), 0.0)), float(max(-np.min(original), 0.0))


def at_ceiling(samples, levels):
    """Where `samples` sit at their polarity's ceiling (`CLIP_LEVEL_SHARE` of it); a ceiling under `CLIP_MIN_LEVEL`
    marks nothing."""
    positive, negative = levels
    mask = np.zeros(len(samples), dtype=bool)
    if positive >= CLIP_MIN_LEVEL:
        mask |= samples >= positive * CLIP_LEVEL_SHARE
    if negative >= CLIP_MIN_LEVEL:
        mask |= samples <= -negative * CLIP_LEVEL_SHARE
    return mask


def masked_lsar(window, missing, coefficients, damaged=None):
    """Refills the samples of `window` at the sorted indices `missing` jointly by least-squares AR interpolation, in
    place; False without room. The unknowns need not be contiguous: the known samples between two runs stay as they
    are and both runs are solved together, so neither is modelled from the other's flat top. `damaged`, a boolean mask
    over the window, marks other samples (another cluster's, still at a ceiling) that are solved as unknowns too, so
    they never act as known data, but are left as they are."""
    order = len(coefficients) - 1
    low, high = int(missing[0]) - order, int(missing[-1]) + 1 + order
    if low < 0 or high > len(window):
        return False
    band = np.zeros(high - low)
    band[: order + 1] = gap_solve.lags_of(coefficients)
    toeplitz = scipy.linalg.toeplitz(band)
    unknown = _unknowns(np.asarray(missing) - low, damaged, (low, high))
    known = np.setdiff1d(np.arange(high - low), unknown)
    rhs = -toeplitz[np.ix_(unknown, known)] @ window[low:high][known]
    try:
        solved = scipy.linalg.solve(toeplitz[np.ix_(unknown, unknown)], rhs, assume_a="pos")
    except (np.linalg.LinAlgError, ValueError):
        return False
    window[missing] = solved[np.isin(unknown, np.asarray(missing) - low)]
    return True


def _unknowns(missing, damaged, band):
    """The sorted band-relative unknowns: `missing` and, when given, the band's `damaged` samples."""
    if damaged is None:
        return missing
    low, high = band
    return np.union1d(missing, np.flatnonzero(np.asarray(damaged, dtype=bool)[low:high]))


def interpolate_runs(window, missing, order, exclude):
    """`interpolate` for the clipped samples `missing` of several runs at once (Janssen's passes on `masked_lsar`).

    The first model is fitted with `missing` and `exclude` left out; each further pass refits it on the window with the
    runs filled (only `exclude` left out) and solves again. `exclude` (other damage) is solved as unknown in the band,
    never read as known data."""
    keep = ~np.asarray(exclude, dtype=bool)
    gap = keep.copy()
    gap[missing] = False
    coefficients = _coefficients(window[gap], order)
    if coefficients is None or not masked_lsar(window, missing, coefficients, exclude):
        return False
    for _ in range(JANSSEN_ITERATIONS - 1):
        masked_lsar(window, missing, impulse_repair._ar_coefficients(window[keep], order), exclude)
    return True


def _declip_cluster(window, cluster, damaged, order):
    """Interpolates one cluster of clipped runs (`(lo, hi)` in the window): a lone run with no other damage within the
    order of it as before, otherwise jointly (`interpolate_runs`). `damaged` marks the window's samples still at a
    ceiling; the cluster's own are its unknowns, the others are left out of the fit and never read as known."""
    lo, hi = cluster[0][0], cluster[-1][1]
    others = damaged.copy()
    others[lo:hi] = False
    if len(cluster) == 1 and not others[slice(max(0, lo - order), hi + order)].any():
        return interpolate(window, lo, hi, order, others)
    missing = np.concatenate([np.arange(a, b) for a, b in cluster])
    return interpolate_runs(window, missing, order, others)


def _clusters(runs, order):
    """The runs grouped where one starts within `order` samples of the last one's end."""
    groups = []
    for run in runs:
        if groups and run[0] - groups[-1][-1][1] <= order:
            groups[-1].append(run)
        else:
            groups.append([run])
    return groups


def declip(window, start, stop, severity, rate):
    """The clipped runs of a clip event interpolated, then held at or beyond their polarity's clip level with their sign.

    Each polarity has its own ceiling (`clip_levels`). Runs closer than the AR order are solved together
    (`interpolate_runs`); clusters are repaired in order, and a repaired cluster is no longer damage, so the next one
    fits on its repaired samples. Every other sample of the window at a ceiling stays out of the fits."""
    original = window[start:stop].copy()
    levels = clip_levels(original)
    clipped = at_ceiling(original, levels)
    if not clipped.any():
        return False
    order, damaged = ar_order(severity), at_ceiling(window, levels)
    clusters = _clusters([(start + lo, start + hi) for lo, hi in impulse_repair._spans(clipped)], order)
    state = (damaged, levels, order)
    return sum(_declip_cluster_or_runs(window, original, (start, cluster), state, rate) for cluster in clusters) > 0


def _declip_cluster_or_runs(window, original, placed, state, rate):
    """A cluster solved jointly; one longer than `AR_GAP_MAX_S` (a dense clipped stretch) run by run, in order, each
    fit reading the runs already repaired. Returns how many solves changed the window."""
    start, cluster = placed
    if len(cluster) > 1 and cluster[-1][1] - cluster[0][0] > AR_GAP_MAX_S * rate:
        return sum(_declip_and_hold(window, original, (start, [run]), state, rate) for run in cluster)
    return int(_declip_and_hold(window, original, placed, state, rate))


def _declip_and_hold(window, original, placed, state, rate):
    """One cluster interpolated and held (`_hold`); its samples stop counting as damage. False when too long or unsolved."""
    start, cluster = placed
    damaged, levels, order = state
    lo, hi = cluster[0][0], cluster[-1][1]
    if hi - lo > AR_GAP_MAX_S * rate or not _declip_cluster(window, cluster, damaged, order):
        return False
    _hold(window, original, (start, lo, hi), levels)
    damaged[lo:hi] = False
    return True


def _hold(window, original, span, levels):
    """Each clipped sample of `window[lo:hi]` held at or beyond its polarity's level with its original sign; the
    cluster's unclipped samples keep their original value."""
    start, lo, hi = span
    source = original[slice(lo - start, hi - start)]
    was = at_ceiling(source, levels)
    ceiling = np.where(source > 0.0, levels[0], levels[1])
    held = np.sign(source) * np.maximum(np.abs(window[lo:hi]), ceiling)
    window[lo:hi] = np.where(was, held, source)


REPAIRS = {"click": fill_gap, "dropout": fill_gap, "crackle": declick, "clip": declip}


def _channels(event, count):
    channel = event.get("channel")
    if channel is None:
        return range(count)
    return [channel] if isinstance(channel, int) and not isinstance(channel, bool) and 0 <= channel < count else []


def _scaled(event, ratio, length):
    """The event's `(start, stop)` in the audio's samples, clamped to it."""
    return min(int(event["start"] * ratio), length), min(int(np.ceil(event["end"] * ratio)), length)


def context_margin(event, start, stop, rate):
    """The context read either side of an event: its own length, at least `CONTEXT_MIN_SAMPLES`; a crackle span's
    capped at `CRACKLE_CONTEXT_S` (or `CONTEXT_MIN_SAMPLES` when that is longer); a long gap's at least
    `gap_similarity.SIMILARITY_CONTEXT_S` while the similarity copy is on (and a split gap's part whose outer span
    took a copy)."""
    margin = max(CONTEXT_MIN_SAMPLES, stop - start)
    if event.get("type") == "crackle":
        margin = min(margin, max(CONTEXT_MIN_SAMPLES, int(round(CRACKLE_CONTEXT_S * rate))))
    if event.get("type") in ("click", "dropout") and (long_gap(stop - start, rate) or _split_copied(event)):
        margin = max(margin, int(round(gap_similarity.SIMILARITY_CONTEXT_S * rate)))
    return margin


def context_bounds(event, span, rate, length):
    """The `(low, high)` context window of `event` over `span` in an array of `length` samples: `context_margin` either
    side, widened for a split gap's copied part to hold its outer span's stretch (`split_reach.widen`)."""
    start, stop = span
    margin = context_margin(event, start, stop, rate)
    return split_reach.widen(event, (max(0, start - margin), min(length, stop + margin)), rate, length)


def pieces(event, start, stop, rate):
    """The `(start, stop)` pieces an event is repaired in: a crackle span past `CRACKLE_BLOCK_S` in blocks of it."""
    block = int(round(CRACKLE_BLOCK_S * rate))
    if event.get("type") != "crackle" or stop - start <= block:
        return [(start, stop)]
    return [(first, min(first + block, stop)) for first in range(start, stop, block)]


def _gap_pick(out, event, bounds, near):
    """The similarity copy's chooser for `event`, or None when it takes none: candidates clear of every other event's
    point damage on the channels it reads (`near`, `event_plan.Near.copy_spans`), and one choice for every channel,
    read on their mean, when the event spans them all or is the common span of an all-channel gap split by a
    channel's own gap (`shared`), so every channel copies the same stretch or every channel keeps its AR fill. A split
    gap's part takes the stretch chosen once for its whole outer span (`_split_pick`)."""
    if event.get("type") not in event_plan.GAP_KINDS:
        return None
    if "pick_memo" in event:
        return _split_pick(out, event, bounds, near)
    return _own_pick(out, event, bounds, near)


def _own_pick(out, event, bounds, near):
    """The chooser read on the event's own span: on the channels' mean for a shared event, per channel otherwise."""
    (start, stop), (low, high), rate = bounds
    if not long_gap(stop - start, rate):
        return None
    exclude = _copy_exclusions(near, event, (low, high))
    gap = (start - low, stop - low)
    if _shared(event) and out.shape[1] > 1:
        shared = gap_similarity.best_start(_aligned_mean(out[low:high]), *gap, rate, exclude)
        return lambda window: (shared, None)
    return lambda window: (gap_similarity.best_start(window, *gap, rate, exclude), None)


def _split_pick(out, event, bounds, near):
    """A split gap's part: its share of the stretch chosen for the gap's whole outer span (`_outer_best`), with its
    gain read on the outer span's neighbourhoods, so the common span and the extensions copy one continuous stretch.
    With no such stretch the common span keeps its AR fill on every channel and an extension takes its own copy."""
    (start, _), (low, high), rate = bounds
    base = event.get("origin", 0) + low
    outer = (event["outer_span"][0] - base, event["outer_span"][1] - base)
    best = _outer_best(out, event, (bounds, outer), near)
    if best is not None and _fits((best - base, *outer), high - low, rate):
        return lambda window: (best - base + start - low - outer[0], (*outer, best - base))
    return None if _shared(event) else _own_pick(out, event, bounds, near)


def _outer_best(out, event, placed, near):
    """The absolute start of the stretch copied over a split gap's whole outer span, or None: chosen once, on the
    channels' mean when the first common part is repaired (a long common span only) and kept in the event's
    `pick_memo`, so every channel copies the same stretch whatever the other parts filled in between. The template's
    neighbourhoods are the outer span's, clear of every channel's extension (pending damage, zeros until filled)."""
    ((start, stop), (low, high), rate), outer = placed
    memo = event["pick_memo"]
    if "best" not in memo and _shared(event) and long_gap(stop - start, rate):
        best = gap_similarity.best_start(_aligned_mean(out[low:high]), *outer, rate, _copy_exclusions(near, event, (low, high)))
        memo["best"] = None if best is None else best + event.get("origin", 0) + low
    return memo.get("best")


def _split_copied(event):
    """Whether `event` is a split gap's part whose outer span took a similarity copy (`_split_pick`)."""
    return event.get("pick_memo", {}).get("best") is not None


def _fits(placed, size, rate):
    """Whether a `(best, start, stop)` copy and both spans' neighbourhoods lie inside a `size`-sample block."""
    best, start, stop = placed
    neighbour = gap_similarity.neighbour_samples(rate)
    return min(best, start) >= neighbour and max(best, start) + stop - start + neighbour <= size


def _copy_exclusions(near, event, bounds):
    """`near`'s point damage on the channels `event` reads (all for a shared event), in `bounds`' samples."""
    if near is None:
        return []
    channel = event.get("channel")
    return near.copy_spans(bounds, None if _shared(event) else {channel})


def _shared(event):
    """Whether `event` is read on every channel: an all-channel gap or the common span of a split one."""
    return event.get("channel") is None or bool(event.get("shared"))


def _aligned_mean(context):
    """The channels' mean over the context window, each channel negatively correlated with the first flipped first, so
    an anti-phase pair adds up instead of cancelling."""
    block = context.astype(np.float64)
    signs = np.where(block.T @ block[:, 0] < 0.0, -1.0, 1.0)
    return (block * signs).mean(axis=1)


def _repair_args(pick, exclude):
    args = {"pick": pick} if pick is not None else {}
    return {**args, "exclude": exclude} if exclude is not None else args


def _pending(near, event, bounds, channel):
    """The mask of `near`'s damage not yet repaired on `channel` over `bounds`, for a gap event; None otherwise."""
    if near is None or event.get("type") not in event_plan.GAP_KINDS:
        return None
    return near.pending(bounds, channel)


def repair_one(out, event, span, rate, near=None):
    """Repairs one event on each of its channels of `out` (in place); returns how many channels changed. `near`
    (`event_plan.Near`) is the map's point damage seen from this event: a gap's fits leave out the damage not yet
    repaired, and a similarity copy never takes a stretch holding any."""
    start, stop = span
    low, high = context_bounds(event, span, rate, len(out))
    pick, changed = _gap_pick(out, event, ((start, stop), (low, high), rate), near), 0
    for channel in _channels(event, out.shape[1]):
        window = out[low:high, channel].astype(np.float64)
        kwargs = _repair_args(pick, _pending(near, event, (low, high), channel))
        if REPAIRS[event["type"]](window, start - low, stop - low, severity_of(event), rate, **kwargs):
            out[start:stop, channel] = window[slice(start - low, stop - low)].astype(out.dtype)
            changed += 1
    return changed


def repair_array(audio, rate, defect_map):
    """`(repaired copy of audio, events repaired)`: each repairable event of `defect_map` repaired in its own samples only.

    `audio` is `(frames, channels)` at `rate`; the map's samples are scaled from its own rate to it.
    """
    out = np.array(audio, dtype=np.float32, copy=True)
    repaired = _repair_spans((len(out), out.shape[1]), rate, defect_map, (lambda lo, hi: out[lo:hi], _store_into(out)))
    return out, repaired


def _store_into(out):
    def store(first, rows):
        out[slice(first, first + len(rows))] = rows

    return store


def _repair_spans(shape, rate, defect_map, access):
    """Repairs each event on its own context window: `access` is `(fetch(lo, hi), store(first, rows))`; the window
    holds `repair_one`'s own margin, so a window repair equals a whole-array one; `shape` is the audio's `(frames,
    channels)`. Returns how many events changed."""
    defect_map = load_map(defect_map)
    if defect_map is None:
        return 0
    frames, channels = shape
    items, damage = event_plan.plan(_scaled_events(defect_map, frames, rate), rate, severity_of, channels)
    picks = {}
    return sum(_repaired_item(item, (frames, rate, damage, picks), access) for item in items)


def _scaled_events(defect_map, frames, rate):
    """The map's repairable events as `(event, start, stop)` in the audio's samples, those left empty dropped."""
    ratio = rate / float(defect_map["sample_rate"])
    scaled = [(event, *_scaled(event, ratio, frames)) for event in repair_events(defect_map)]
    return [item for item in scaled if item[2] > item[1]]


def _repaired_item(item, shape, access):
    """1 when any piece of the planned `(event, start, stop, rank)` changed, else 0."""
    event, start, stop, rank = item
    frames, rate, damage, _ = shape
    if "common" in event:
        return _repaired_split(item, shape, access)
    near = functools.partial(event_plan.Near, damage, rank)
    return max(_repair_window(event, piece, (frames, rate, near), access) for piece in pieces(event, start, stop, rate))


def _repaired_split(item, shape, access):
    """One channel's part of an all-channel gap split by that channel's own gap (`event_plan.merged_gaps`): the common
    span first, exactly as every channel fills it (its AR seed, its similarity pick read on the channels' mean, the
    channel's extension solved as unknown), then each extension past it with its own fill. 1 when any part changed."""
    event, start, stop, rank = item
    frames, rate, damage, picks = shape
    common, outer = tuple(event["common"]), tuple(event["outer"])
    extensions = _extensions((start, stop), common)
    plain = {key: value for key, value in event.items() if key not in ("common", "outer")}
    shared = functools.partial(event_plan.Near, damage, rank, part=(extensions, outer))
    near = functools.partial(event_plan.Near, damage, rank)
    split = {**plain, "outer_span": outer, "pick_memo": picks.setdefault((common, outer), {})}
    done = [_repair_window({**split, "shared": True}, common, (frames, rate, shared), access)]
    return max(done + [_repair_window(split, part, (frames, rate, near), access) for part in extensions])


def _extensions(span, common):
    """The non-empty stretches of `span` before and after `common`."""
    return [part for part in ((span[0], common[0]), (common[1], span[1])) if part[1] > part[0]]


def _repair_window(event, span, shape, access):
    """One event repaired in its context window; 1 when a channel changed (its event samples stored back), else 0.
    `shape` is `(frames, rate, near)`, `near(low)` the event's `event_plan.Near` for a window starting at `low`."""
    (start, stop), (frames, rate, near), (fetch, store) = span, shape, access
    low, high = context_bounds(event, (start, stop), rate, frames)
    window = np.array(fetch(low, high), dtype=np.float32, copy=True)
    if "pick_memo" in event:
        event = {**event, "origin": low}
    if not repair_one(window, event, (start - low, stop - low), rate, near(low)):
        return 0
    store(start, window[slice(start - low, stop - low)])
    return 1


def repair_file(source_wav, output_dir, defect_map, label="Event Repair"):
    """`source_wav` with its events repaired, written into `output_dir`; `source_wav` itself when nothing was repaired.

    Streamed: the source is copied blockwise as 32-bit float (`wav_blocks.copy_float`), then each event's context is
    read from the copy and only the event's samples written back, so a long group file is never held whole."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{Path(source_wav).stem}_events.wav"
    with atomic_target(target) as partial:
        rate = wav_blocks.copy_float(source_wav, partial)
        with sf.SoundFile(str(partial), "r+") as handle:
            access = (lambda lo, hi: wav_blocks.read_rows(handle, lo, hi), lambda first, rows: wav_blocks.write_rows(handle, first, rows))
            count = _repair_spans((handle.frames, handle.channels), rate, defect_map, access)
        if not count:
            Path(partial).unlink()
    if not count:
        log_msg(f"    [{label}] No event needed a repair.")
        return source_wav
    log_msg(f"    [{label}] Repaired {count} of {len(repair_events(load_map(defect_map)))} defect-map event(s) in place.")
    return target


def print_source(source_wav, audio_dir, strategy):
    """The audio the noise prints learn from: the event-repaired source with `two_pass_repair_before_print` on and a
    repairable event in the strategy's print map (`print_map`, the incumbent's, read by no render repair) or its defect
    map, else `source_wav` itself. `two_pass_whole_repair` alone repairs the render, never the print source."""
    if not cfg.TWO_PASS_REPAIR_BEFORE_PRINT or not isinstance(strategy, dict):
        return source_wav
    defect_map = strategy_map({**strategy, "defect_map": strategy.get("print_map", strategy.get("defect_map"))})
    if not repair_events(defect_map):
        return source_wav
    return repair_file(source_wav, Path(audio_dir) / "print_source", defect_map, label="Print Source")
