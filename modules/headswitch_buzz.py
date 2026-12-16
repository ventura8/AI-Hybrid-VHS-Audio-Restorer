"""Head-switching buzz repair: interpolation over each field-locked glitch, inside the defect map's buzz spans.

A helical-scan deck switches video heads once per field, and on a Hi-Fi or a linear track that picks up the switch
the audio carries a short glitch at every switch: a train whose fundamental is the video field rate (50 Hz PAL,
60000/1001 Hz NTSC), its spectrum a comb on that rate's harmonics. A comb of notches would take that comb out, and
the midrange with it, so this never notches (hifi-decode interpolates over the switch, the method this follows):

1. Detect. The span is whitened by a short prediction filter, so programme reads as a flat residual and the glitch
   as an outlier (read forward and backward, the smaller kept, so neither filter's smear counts). The fundamental is
   the field rate, one switch per field (VERIFIED.md 8): the outlier envelope's spectrum is searched for the
   strongest comb of its harmonics within hifi-decode's +-10 % of each standard's rate, and a fold of the envelope
   on the comb's period must peak well over its median, and at that phase in each third of the fold too, or there
   is no train (one click peaks one third's fold, not all three). It must land once on every field: every class of
   fields modulo 2 and 3 holds the peak, and the folds at half and two thirds of the period stand lower. A train the
   plain fold refuses is folded again on the envelope's running maximum, so wow does not blur it, and its glitches
   are found again on the phase their neighbours carry (`retrack`). A span with a sample
   that is not finite reads no train.
2. Locate. From the fold's phase each glitch is predicted one field on, pulled onto the peaks it finds, and found
   to the sample as the envelope's peak within hifi-decode's 200 us of the prediction. Where the train is present
   (its neighbouring fields' peaks over the envelope half a field away) a field is interpolated at its peak, unless
   a strong train's glitch is missing there. A run of presence ends where its peaks stop standing out.
3. Template (`two_pass_buzz_template`, off). Over one frame (two fields, one per head, so a difference between the
   heads is taken too), the median of the 50-200 quietest frames is each head's own transient and its ringing; it
   is subtracted at every glitch of that head (the field's parity, counted across a skipped field). Only frames
   well under the glitch's own level (the median of its aligned windows) count as quiet; with
   fewer than 50 of them (programme with no pauses) there is no template.
4. Repair. Each glitch's core, padded by hifi-decode's 35 us, is refilled by Janssen's iterated least-squares
   autoregressive interpolation (order min(3H + 2, w / 3) for a gap of H samples in a window of w, 50 iterations:
   the confirmed frame-wise baseline of Mokry and Rajmic 2020).

The change is ramped in and out at the span's edges (`defect_span_apply.edge_ramp`), and nothing outside a span moves.
Key `two_pass_buzz_repair`, off until the AI ear confirms it.
"""

import contextlib
import functools
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter1d

from . import burg_kernel, defect_span_apply
from .config import TWO_PASS_BUZZ_REPAIR, TWO_PASS_BUZZ_TEMPLATE
from .impulse_repair import _ar_coefficients, _residual
from .memory_guard import reraise_unrecoverable
from .stage_names import stage_output
from .utils import log_msg

# Video field rates, the buzz's fundamental (VERIFIED.md 8: IEC 60774-1 section 5.5.2 puts one head switch in every
# field, and hifi-decode sets `headswitch_hz = field_rate`): PAL 50 Hz, NTSC 60000/1001 Hz.
FIELD_RATES_HZ = (50.0, 60000.0 / 1001.0)
# The comb search either side of each nominal rate (hifi-decode's +-10 % drift), on this many harmonics of the
# outlier envelope's spectrum, read over the span's first `SEARCH_S`.
RATE_DRIFT = 0.10
COMB_HARMONICS = 20
SEARCH_S = 20.0
# The fold the phase and the glitch's shape are read on: this long, its rate refined over +-`FOLD_SEARCH_STEPS`
# steps of a fifth of the comb's resolution.
FOLD_S = 2.0
FOLD_SEARCH_STEPS = 10
# A train is there when its fold peaks this far over the fold's median, in robust deviations of the fold.
MIN_COMB_PROMINENCE = 6.0
# Fewer fields than this cannot show a train.
MIN_FIELDS = 8
# A fold bin's robust deviation is read no lower than this over the root of the fields it averages (the envelope's
# own scatter, in block deviations, shrinking as a bin averages more fields): on clean programme a fold's spread
# falls near zero, and one click would then stand `MIN_COMB_PROMINENCE` over it.
FOLD_NOISE = 0.5
# A train repeats in every part of its fold: the fold window is cut into this many parts, and the full fold's peak
# must stand this far over each part's own median (its robust deviations, the same floor). One click, or a scatter
# of them, lands in one part at that phase, not in all.
SUBFOLDS = 3
MIN_SUBFOLD_PROMINENCE = 2.5
# A train lands on every field: the fields are split by their index modulo each of these, and every class's fold must
# hold the peak (`MIN_SUBFOLD_PROMINENCE`). A click train at half or a third of the field rate leaves a class empty.
FIELD_CLASSES = (2, 3)
# A train lands once a field: its fold at these shares of the period must stand under the field fold's prominence by
# this ratio. A field-rate train reads about 0.7 there (its clicks fold onto half the bins' samples); a click train at
# 2x or 1.5x the field rate reads 1.4-2.4, its field fold holding two or three peaks.
ALIAS_SHARES = (0.5, 2.0 / 3.0)
MAX_ALIAS_RATIO = 1.0
# Wow moves a glitch off the fold's straight phase line: 0.1 % at 0.5 Hz swings it about 15 samples at 48 kHz, which
# blurs a one-sample peak out of the 2 s fold and its thirds. A train the plain fold refuses is folded once more on
# the envelope's running maximum over this half-width, and is then located this much farther from its prediction.
WOW_HALF_S = 340e-6
# The wow fallback's wide search lands a weak train's field on a programme peak (glitch 0.15 in noise of 0.05 RMS
# under 0.1 % wow: 215 of 1,000 fields off their glitch). Its located glitches are so read as a tracked phase: a
# quadratic in the field index through the neighbours' positions, the one through three of them that the most
# others lie within the radius of, refitted on those. The fit over `WOW_TRACK_NEAR_FIELDS` either side follows
# 0.3 % flutter at 8 Hz; it is kept where it holds the field and its two neighbours and `WOW_TRACK_SHARE` of the
# window, else the fit over `WOW_TRACK_FIELDS` either side rides out the programme peaks. The glitch is found
# again within the radius of it (0 off). Round 4's median of the neighbours carried by whole periods cancelled
# linear drift only (0.3 % at 4 Hz moved 1,739 of 3,000 exact glitches off) and biased an edge or a gap's field,
# whose neighbours lie on one side; a fit in the field index reads them without bias (round 5).
WOW_TRACK_FIELDS = 6
WOW_TRACK_NEAR_FIELDS = 3
WOW_TRACK_SHARE = 0.8
WOW_TRACK_RADIUS_S = 42e-6
# A field off its fit is moved, or kept, field by field (round 7): a loss is carried where the gains within this
# many fields, each clipped to this many times the median candidate's, sum over 0 (round 5's flutter grid: 66,507
# found, round 6's train-wide sum 66,511; worse than `retrack` off on 0 of the review's 344 wow cases). Its
# polarity is the majority of its own parity's fields within this many either side.
MOVE_NEIGHBOURS = 150
MOVE_CLIP = 4.0
POLARITY_FIELDS = 8
# The glitch's core: the fold's bins this many robust deviations over its median and at least this share of the
# peak's height, padded by hifi-decode's 35 us either side, no longer than the maximum.
GLITCH_EDGE_DEVIATIONS = 4.0
GLITCH_EDGE_SHARE = 0.05
GLITCH_PAD_S = 35e-6
GLITCH_MAX_S = 0.002
# How far from its prediction a glitch is looked for (hifi-decode's 200 us neighbour range), and the outlier
# envelope (in block deviations) it must reach there.
LOCATE_RADIUS_S = 200e-6
LOCATE_MIN = 4.0
# A field whose fill does not look like its head's glitch keeps the audio it had before the fill (round 8): its change taken away
# against its head's median change stands this many times the median field's off that shape (and over this share of
# the median change's size: a clean train's exact fills leave the median tiny), its size this many times the median
# change's, or it points against the median change. A programme transient the located instant sat
# on was interpolated away: over the review's hit spans every variant read 2.2 dB under the unrepaired audio.
PROGRAMME_SHAPE_RATIO = 2.0
PROGRAMME_SHAPE_SHARE = 0.5
PROGRAMME_SIZE_RATIO = 3.0
# Round 9: under loud programme the fill's own prediction error dominates a field's change, so each test above is
# widened by this share of the programme's level around the gap over its head's median level (the quieter of the two
# flanks, `PROGRAMME_FLANK_GAPS` gaps wide each, so a transient's onset, quiet before the gap, earns none), times
# the root of the gap's length: the error of a fill as loud as the programme around it.
PROGRAMME_INTERP_SHARE = 0.5
PROGRAMME_FLANK_GAPS = 12
# ... and a change is read against its head's median moved by up to this many samples, the closest (a located
# instant a sample off its glitch).
PROGRAMME_SHIFT = 1
PROGRAMME_UNMOVED_RATIO = 1.5
# Round 10: a median ringing near fs/2 flips sign a sample over, so a programme change of the opposite polarity fits
# the moved median with a positive scale. Round 11: every shift is offered for the shape distance, and a change that
# the unmoved median, inverted, already explains to within `PROGRAMME_SHAPE_SHARE` of its size keeps the unmoved
# median's (negative) scale. Round 10 dropped every shift correlating under half the median's energy, which on a
# median ringing at 4 samples a period or fewer (fs/4 to fs/3, correlation -0.41 at fs/3) refused a real glitch
# located a sample off. Round 12: each moved median is scaled by its own energy (the unmoved one's misread the
# shift that drops the first sample), and a change keeps the unmoved scale, of either sign, where the unmoved median
# explains it to within `PROGRAMME_SHAPE_SHARE` of its own size and it is at least that share of the median's.
# Round 13: ... unless the median moved a sample earlier fits `PROGRAMME_UNMOVED_RATIO` times closer than the unmoved
# one: near fs/2 and fs/4 a glitch a sample early differs from the inverted median only at the window's edge
# sample, so the closest shift decides there (synthetic sweep, 175,680 cases: 2,501 misread fields to 1,269).
# Presence is judged over this many fields either side: the train is there when their glitches' median envelope
# stands this far over the median half a field away, and a field there keeps its glitch at `LOCATE_MIN` or at this
# share of its neighbours' level, whichever is lower.
LOCAL_FIELDS = 50
LOCAL_RATIO = 1.08
LOCAL_SHARE = 0.5
# A prediction is re-anchored on a glitch this far over the envelope's scatter, and pulled by this share of the
# distance to any other peak: a weak train's fields are not told from the programme one at a time, and anchoring
# on a programme peak would walk the prediction off, while the pull's errors average out over the fields.
ANCHOR_MIN = 8.0
# A run of presence ends where its fields' peaks stop standing over the midpoint of the train's and the off-field
# medians (a field over it +1, under it -1, the running sum's peak), when that moves the end by at least this many
# fields: a weak train under loud programme loses a field or two that way at random, a train's tail of noise 15-35.
MIN_TRIM_FIELDS = 6
TRACK_GAIN = 0.1
# Janssen: iterations (VERIFIED.md 2: the frame-wise baseline's 50) and the context either side of a gap as a
# multiple of the order, so the window w keeps the order rule's w / 3 at or over 3H + 2.
JANSSEN_ITERATIONS = 50
CONTEXT_FACTOR = 4
MIN_CONTEXT = 256
# Gaps over this many samples take gap-wise Burg Janssen (Mokry & Rajmic 2024, VERIFIED.md 1-2: order 1280 of its
# 512-2048, 4096 samples of context either side, three passes, as modules/event_repair.py). Measured on this
# module's glitch widths (60 gaps each, a formant voice and a chord): at 6 samples LSAR read 0.3 dB better, at 12
# Burg 0.2-1.3 dB, at 20 Burg 0.9-3.4 dB. Burg costs about 0.1 s a glitch.
LSAR_MAX_SAMPLES = 8
BURG_ORDER = 1280
BURG_CONTEXT = 4096
BURG_ITERATIONS = 3
# Template: built over one frame (two fields, one per head; VERIFIED.md 8), the median of the quietest frames, at
# least 50 and at most 200 of them, around each glitch for this half-length.
TEMPLATE_MIN_FRAMES = 50
TEMPLATE_MAX_FRAMES = 200
TEMPLATE_HALF_S = 0.001
# A frame counts as quiet only when its level is at most this share of the glitches' median peak (-26 dB): on
# programme with no pauses the quietest frames are loud, and their median is programme, not the glitch.
TEMPLATE_QUIET_SHARE = 0.05
# The spans' channels, and a long span's blocks, read only the untouched source, so they are estimated side by side
# in this many processes at most (fewer on a smaller machine), each result written exactly as the serial loop wrote
# it. Below `POOL_MIN_S` of span audio (all channels) the processes' start-up would cost more than they save: the
# repair runs at about 3x real time a channel, Burg's 1280 sequential steps a glitch, and each glitch's Burg reads its
# neighbours' refills, so one channel's train cannot be split.
MAX_WORKERS = 4
POOL_MIN_S = 20.0
STAGE_FAILURES = (OSError, RuntimeError, ValueError, MemoryError, np.linalg.LinAlgError)


def fold(envelope, period, bins):
    """The mean of `envelope` in each of `bins` phase bins of `period` samples."""
    phase = np.floor(np.mod(np.arange(len(envelope)), period) * (bins / period)).astype(np.int64) % bins
    counts = np.bincount(phase, minlength=bins)
    return np.bincount(phase, weights=envelope, minlength=bins) / np.maximum(counts, 1)


def _spread(profile, fields):
    """(median, robust deviation) of a fold of `fields` fields, the deviation no lower than the envelope's scatter."""
    median = float(np.median(profile))
    floor = FOLD_NOISE / np.sqrt(max(fields, 1.0))
    return median, max(1.4826 * float(np.median(np.abs(profile - median))), floor)


def prominence(profile, fields):
    """How far a fold's peak stands over its median, in robust deviations."""
    median, spread = _spread(profile, fields)
    return (float(np.max(profile)) - median) / spread


def _class_support(window, period, labels, classes):
    """The least prominence, over the samples' `classes` label classes, of each class's fold at the full fold's peak.

    Every class is folded on the same phase grid as the whole, and its peak is read within one bin of the whole's.
    """
    bins = int(round(period))
    phase = np.floor(np.mod(np.arange(len(window)), period) * (bins / period)).astype(np.int64) % bins
    near = np.arange(-1, 2) + int(np.argmax(fold(window, period, bins)))
    scores = []
    for label in range(classes):
        chosen = labels == label
        counts = np.maximum(np.bincount(phase[chosen], minlength=bins), 1)
        profile = np.bincount(phase[chosen], weights=window[chosen], minlength=bins) / counts
        median, spread = _spread(profile, np.count_nonzero(chosen) / period)
        scores.append((float(np.max(profile[near % bins])) - median) / spread)
    return min(scores)


def subfold_support(window, period):
    """The least prominence, over the window's `SUBFOLDS` consecutive parts, of each part's fold at the peak phase."""
    labels = np.concatenate([np.full(len(part), index) for index, part in enumerate(np.array_split(window, SUBFOLDS))])
    return _class_support(window, period, labels, SUBFOLDS)


def field_support(window, period, classes):
    """The least prominence, over the fields' classes modulo `classes`, of each class's fold at the peak phase.

    A field is counted from half a period before the fold's peak, so each glitch sits in the middle of its field.
    """
    peak = np.argmax(fold(window, period, int(round(period)))) * period / int(round(period))
    labels = np.floor((np.arange(len(window)) - peak + period / 2) / period).astype(np.int64) % classes
    return _class_support(window, period, labels, classes)


def alias_ratio(window, period, score):
    """The largest prominence of the window's folds at `ALIAS_SHARES` of the period, over the field fold's `score`."""
    folds = [prominence(fold(window, share * period, int(round(share * period))), len(window) / (share * period)) for share in ALIAS_SHARES]
    return max(folds) / max(score, 1e-9)


def is_train(window, period, score):
    """Whether the fold is a field-locked train: prominent, in every part of the window, on every field, once a field."""
    if score < MIN_COMB_PROMINENCE or subfold_support(window, period) < MIN_SUBFOLD_PROMINENCE:
        return False
    if min(field_support(window, period, classes) for classes in FIELD_CLASSES) < MIN_SUBFOLD_PROMINENCE:
        return False
    return alias_ratio(window, period, score) < MAX_ALIAS_RATIO


def comb_rate(envelope, sample_rate, rates=FIELD_RATES_HZ):
    """(rate, step) of the strongest comb on the envelope's spectrum within `RATE_DRIFT` of a field rate.

    `step` is the search's own resolution in hertz: the spectrum's bin over the harmonics summed.
    """
    power = np.abs(np.fft.rfft(envelope - np.mean(envelope))) ** 2
    resolution = sample_rate / float(len(envelope))
    harmonics = np.arange(1, COMB_HARMONICS + 1)
    best = (float(rates[0]), -1.0)
    for nominal in rates:
        candidates = np.arange(nominal * (1 - RATE_DRIFT), nominal * (1 + RATE_DRIFT), resolution / COMB_HARMONICS)
        bins = np.rint(np.outer(candidates, harmonics) / resolution).astype(np.int64)
        scores = power[np.clip(bins, 0, len(power) - 1)].sum(axis=1)
        index = int(np.argmax(scores))
        if scores[index] > best[1]:
            best = (float(candidates[index]), float(scores[index]))
    return best[0], resolution / COMB_HARMONICS


def best_period(envelope, sample_rate, rate, step_hz):
    """(period in samples, prominence) of the sharpest fold near the comb's rate."""
    best = (sample_rate / rate, 0.0)
    for candidate in rate + 0.2 * step_hz * np.arange(-FOLD_SEARCH_STEPS, FOLD_SEARCH_STEPS + 1):
        period = sample_rate / candidate
        score = prominence(fold(envelope, period, int(round(period))), len(envelope) / period)
        if score > best[1]:
            best = (float(period), score)
    return best


def _edge_level(profile, fields):
    """The fold's level the glitch's core stands over.

    `GLITCH_EDGE_DEVIATIONS` robust deviations over its median, and no less than `GLITCH_EDGE_SHARE` of the peak's
    height over it: a fold of many fields is smooth, and its deviation alone would take in the glitch's faint skirts,
    whose interpolation costs more programme than they hold.
    """
    median, spread = _spread(profile, fields)
    return median + max(GLITCH_EDGE_DEVIATIONS * spread, GLITCH_EDGE_SHARE * (float(np.max(profile)) - median))


def _extent(profile, peak, level, step, limit):
    """How many bins next to the peak, going `step` (+1 or -1), stay over `level`, up to `limit`."""
    bins = len(profile)
    count = 0
    while count < limit and profile[(peak + step * (count + 1)) % bins] > level:
        count += 1
    return count


def glitch_shape(profile, period, sample_rate, fields):
    """(phase of the glitch's peak in samples, samples before it, samples after it) from the train's fold."""
    peak = int(np.argmax(profile))
    level = _edge_level(profile, fields)
    limit = max(1, int(GLITCH_MAX_S * sample_rate) // 2)
    scale = period / len(profile)
    pad = int(np.ceil(GLITCH_PAD_S * sample_rate))
    before = int(np.ceil(_extent(profile, peak, level, -1, limit) * scale)) + pad
    after = int(np.ceil(_extent(profile, peak, level, 1, limit) * scale)) + pad + 1
    return peak * scale, before, after


def _peak_near(envelope, centre, radius):
    """The envelope's peak within `radius` of `centre`."""
    centre = min(int(round(centre)), len(envelope) - 1)
    low, high = max(0, centre - radius), min(len(envelope), centre + radius + 1)
    return low + int(np.argmax(envelope[low:high]))


def track(envelope, phase, period, radius):
    """(peak, its envelope, the envelope's peak half a field away) for every field of the train.

    Each field is predicted one period after the last prediction, moved onto the last peak: all the way where that
    peak reached `ANCHOR_MIN`, else by `TRACK_GAIN` of the distance. A missed or weak field so never walks the
    prediction off, and the slow pull follows a period read a little off over the fold, or wow, without compounding.
    """
    rows = []
    predicted = float(phase)
    while predicted < len(envelope):
        found = _peak_near(envelope, predicted, radius)
        off = _peak_near(envelope, (predicted + period / 2) % len(envelope), radius)
        rows.append((found, envelope[found], envelope[off]))
        gain = 1.0 if envelope[found] >= ANCHOR_MIN else TRACK_GAIN
        predicted += gain * (found - predicted) + period
    return np.asarray(rows, dtype=np.float64).reshape(-1, 3)


def _runs(mask):
    """(start, stop) of each run of True in a boolean array."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return edges.reshape(-1, 2)


def bound_runs(present, above):
    """`present` with each run's ends moved in to the fields where its peaks stop standing `above` more than not.

    Within a run, a field scores +1 when its peak is above and -1 when not; the run ends where the running sum from
    its start peaks, and starts where the running sum from its end peaks (`_trimmed`). A window of `LOCAL_FIELDS`
    either side reads the train present until nearly half its fields have gone, so on its own it ran a second past
    the train's ends.
    An end at the span's own edge stays: there a weak train under loud programme reads like noise field by field
    (10-15 of its fields would go at -30 dBFS), and the defect map's span already ends near the buzz.
    """
    bounded = np.zeros(len(present), dtype=bool)
    for start, stop in _runs(present):
        bounded[_bounded_run(above[start:stop], start, start == 0, stop == len(present))] = True
    return bounded


def _bounded_run(above, start, opens, closes):
    """The fields a run of presence keeps (`bound_runs`); `opens` and `closes` tell its ends at the span's edges.

    A run inside the span whose peaks stand under more often than over keeps nothing: it is the noise between trains.
    """
    score = np.where(above, 1.0, -1.0)
    if not (opens or closes) and score.sum() < 0:
        return slice(0, 0)
    last = _trimmed(len(score) - 1, int(np.argmax(np.cumsum(score))), closes)
    first = _trimmed(0, len(score) - 1 - int(np.argmax(np.cumsum(score[::-1]))), opens)
    return slice(start + first, start + last + 1)


def _trimmed(end, moved, at_edge):
    """A run's end: where it was at the span's edge or when `moved` is under `MIN_TRIM_FIELDS` in, else `moved`."""
    return end if at_edge or abs(end - moved) < MIN_TRIM_FIELDS else moved


def _local_median(values):
    """Each field's median over its `LOCAL_FIELDS` neighbours either side (fewer at the span's edges)."""
    padded = np.pad(values, LOCAL_FIELDS, constant_values=np.nan)
    return np.nanmedian(np.lib.stride_tricks.sliding_window_view(padded, 2 * LOCAL_FIELDS + 1), axis=1)


def locate(envelope, phase, period, radius):
    """The glitches to interpolate: the envelope's peak near each field where the train is present.

    The train is present around a field when its neighbours' peaks stand `LOCAL_RATIO` over the envelope half a field
    away (medians). There a field keeps its peak when it reaches `LOCATE_MIN`, or `LOCAL_SHARE` of its neighbours'
    peaks where those stay under it: a weak train's glitch is not told from the programme one field at a time, while
    a strong train's missing glitch stands far under its neighbours and keeps no glitch. Each run of presence ends
    where its peaks stop standing over the midpoint of the two medians (`bound_runs`).
    """
    rows = track(envelope, phase, period, radius)
    if not len(rows):
        return np.zeros(0, dtype=np.int64)
    level, off = _local_median(rows[:, 1]), _local_median(rows[:, 2])
    present = bound_runs(level >= LOCAL_RATIO * off, rows[:, 1] > (level + off) / 2)
    keep = present & (rows[:, 1] >= np.minimum(LOCATE_MIN, LOCAL_SHARE * level))
    return rows[keep, 0].astype(np.int64)


def _one_way(signal):
    """The magnitude of a signal's prediction residual in its blocks' robust deviations (0 where a block is unread)."""
    return _scaled(*_residual(signal))


def _scaled(residual, scale):
    """`residual`'s magnitude in its blocks' robust deviations `scale` (0 where a block is unread)."""
    return np.where(np.isfinite(scale), np.abs(residual) / scale, 0.0)


def outlier_envelope(signal):
    """How far each sample stands out of what predicts it, read both ways and the smaller kept.

    A forward prediction filter smears an impulse over the order's samples after it, a backward one over those before
    it; only the impulse itself stands out both ways, so the glitch is located, and sized, without the smear.
    """
    return envelope_and_polarity(np.asarray(signal, dtype=np.float64))[0]


def envelope_and_polarity(signal):
    """(`outlier_envelope`, the sign of the forward prediction residual): one forward residual read for both."""
    residual, scale = _residual(signal)
    return np.minimum(_scaled(residual, scale), _one_way(signal[::-1])[::-1]), np.sign(residual)


def detect(signal, sample_rate, rates=FIELD_RATES_HZ):
    """(glitch samples, before, after, period) of a field-locked train in a mono signal, or None when there is none.

    The glitches are located one per field: the buzz's fundamental is the field rate (VERIFIED.md 8). A signal with
    a sample that is not finite has no train read on it, so the span alone is left as it is.
    """
    signal = np.asarray(signal, dtype=np.float64)
    if not np.all(np.isfinite(signal)):
        return None
    envelope, polarity = envelope_and_polarity(signal)
    head = envelope[: int(SEARCH_S * sample_rate)]
    if len(head) < MIN_FIELDS * sample_rate / min(rates):
        return None
    radius = max(1, int(round(LOCATE_RADIUS_S * sample_rate)))
    plain = _folded_train(head, sample_rate, rates, 0)
    if plain is not None:
        period, profile, fields = plain
        phase, before, after = glitch_shape(profile, period, sample_rate, fields)
        return _located(locate(envelope, phase, period, radius), before, after, period)
    return _wow_train(envelope, head, sample_rate, rates, radius, polarity * envelope)


def _folded_train(head, sample_rate, rates, half):
    """(period, fold profile, fields folded) of a train on the envelope's running maximum over `half` samples either side, or None."""
    smoothed = maximum_filter1d(head, 2 * half + 1) if half else head
    rate, step_hz = comb_rate(smoothed, sample_rate, rates)
    window = smoothed[: int(FOLD_S * sample_rate)]
    period, score = best_period(window, sample_rate, rate, step_hz)
    if not is_train(window, period, score):
        return None
    return period, fold(window, period, int(round(period))), len(window) / period


def _wow_train(envelope, head, sample_rate, rates, radius, signed):
    """`detect`'s result for a train only the smoothed fold holds, its glitch's shape read on the located glitches."""
    half = max(1, int(round(WOW_HALF_S * sample_rate)))
    found = _folded_train(head, sample_rate, rates, half)
    if found is None:
        return None
    period, profile, _fields = found
    instants = locate(envelope, np.argmax(profile) * period / len(profile), period, radius + half)
    if not len(instants):
        return None
    instants = retrack(envelope, instants, period, int(round(WOW_TRACK_RADIUS_S * sample_rate)), signed)
    aligned = aligned_profile(envelope, instants, int(GLITCH_MAX_S * sample_rate))
    _phase, before, after = glitch_shape(aligned, len(aligned), sample_rate, len(instants))
    return instants, before, after, period


def retrack(envelope, instants, period, radius, signed=None):
    """The glitches found again within `radius` of their tracked phase (`WOW_TRACK_FIELDS`); 0 keeps them.

    A field standing off the fit by more than `radius` moves to the peak near it where the peak reads more glitch
    score than the field's own (`_moves_gain`, field by field), a peak two fields reach counted for the one nearer
    its fit only. Under 0.3 % wow at 8 Hz with 0.1 % flutter at 20 Hz, under 3 fields a cycle, the quadratic cannot
    follow and its peaks are the noise beside glitches already found: those fields then stay as located. Every field
    is kept (`distinct_fields`). `instants` are sorted.
    """
    if radius < 1 or not len(instants):
        return instants
    centres = tracked_positions(instants, period, radius)
    found = np.asarray([_peak_near(envelope, centre, radius) for centre in centres], dtype=np.int64)
    found = _shared_peaks_back(np.where(np.abs(instants - centres) > radius, found, instants), instants, centres)
    moved = (found != instants) & _moves_gain(signed, instants, found, period)
    return distinct_fields(np.where(moved, found, instants), instants, centres)


def _shared_peaks_back(found, instants, centres):
    """`found` with a peak that another field already holds, or that two fields reach, left to the field nearest its
    fit; the others keep their own instants, so no peak is scored twice."""
    held = np.isin(found, instants[found == instants]) & (found != instants)
    found = np.where(held, instants, found)
    return np.where(_repeats(found, instants, centres), instants, found)


def _repeats(chosen, instants, centres):
    """Whether each field's choice repeats one a field nearer its fit (in `chosen`'s order of ties) already made."""
    order = np.lexsort((np.abs(instants - centres), chosen))
    repeat = np.zeros(len(chosen), dtype=bool)
    repeat[order[1:]] = chosen[order[1:]] == chosen[order[:-1]]
    return repeat


def _moves_gain(signed, instants, found, period):
    """Whether each candidate field's move gains: its peak near the fit reads more signed glitch score than its own,
    or its neighbours carry it.

    The score is the outlier level signed by the field's local polarity (`field_polarity`), so a programme peak of
    the other polarity scores near nothing; where the neighbours hold no polarity it is the level itself. Wow's
    real glitches often read under the noise peak a field sits on, so a field that loses still moves where the
    gains within `MOVE_NEIGHBOURS` fields, each clipped to `MOVE_CLIP` times the median candidate's, sum over 0
    and its own loss stays within that clip: one large loss vetoes no other field, one large gain carries no other,
    and a loss past the clip is never carried. Without a signed envelope every candidate moves (round 5)."""
    if signed is None:
        return np.ones(len(instants), dtype=bool)
    polarity = field_polarity(signed, instants, period)
    own, near = signed[instants], signed[found]
    candidate = found != instants
    gain = np.where(polarity == 0, np.abs(near) - np.abs(own), polarity * (near - own))
    gain = np.where(candidate, gain, 0.0)
    return (gain > 0) | _carried(gain, candidate)


def _carried(gain, candidate):
    """Whether each candidate's loss is carried: its neighbours' clipped gains sum over 0 and the loss is in the clip."""
    if not candidate.any():
        return candidate
    bound = MOVE_CLIP * np.median(np.abs(gain[candidate]))
    local = _window_sum(np.clip(gain, -bound, bound), MOVE_NEIGHBOURS)
    return candidate & (local > 0) & (gain >= -bound)


def _window_sum(values, half):
    """Each entry's sum over the entries within `half` positions of it, through one cumulative sum."""
    cumulative = np.concatenate(([0.0], np.cumsum(values)))
    index = np.arange(len(values))
    return cumulative[np.minimum(index + half + 1, len(values))] - cumulative[np.maximum(index - half, 0)]


def field_polarity(signed, instants, period):
    """Each field's polarity: the majority sign of the `POLARITY_FIELDS` fields of its own parity either side of it
    (about twice as many fields), itself left out (0 without a two-to-one majority). A head-switching train may
    alternate polarity field to field, or change it along the tape; one train-wide sign reads 0 on the first and
    moved nothing (round 6)."""
    field = np.concatenate(([0], np.cumsum(np.round(np.diff(instants) / period)))).astype(np.int64)
    signs = np.sign(signed[instants])
    polarity = np.zeros(len(instants))
    for parity in (0, 1):
        members = np.flatnonzero(field % 2 == parity)
        votes = _window_sum(signs[members], POLARITY_FIELDS) - signs[members]
        count = _window_sum(np.ones(len(members)), POLARITY_FIELDS) - 1.0
        polarity[members] = np.where(np.abs(votes) >= count / 3.0, np.sign(votes), 0.0)
    return polarity


def distinct_fields(chosen, instants, centres):
    """`chosen` with each field that lands on a peak another field took sent back to its own instant, the one nearest
    its fit keeping the peak; a field sent back onto another's choice sends that one back in turn, so only the
    colliding fields return. Sorted, one per field."""
    kept = np.where(_repeats(chosen, instants, centres), instants, chosen)
    clash = _clashing(kept, instants)
    while clash.any():
        kept = np.where(clash, instants, kept)
        clash = _clashing(kept, instants)
    return np.sort(kept).astype(np.int64)


def _clashing(kept, instants):
    """The moved fields whose choice another field also holds."""
    values, counts = np.unique(kept, return_counts=True)
    return np.isin(kept, values[counts > 1]) & (kept != instants)


def tracked_positions(instants, period, radius):
    """Each sorted instant's tracked position (`tracked_position`), its windows found by bisection: O(n log n)."""
    windows = [_window_bounds(instants, period, fields) for fields in (WOW_TRACK_NEAR_FIELDS, WOW_TRACK_FIELDS)]
    return np.asarray([_tracked_at(instants, k, period, radius, windows) for k in range(len(instants))])


def _window_bounds(instants, period, fields):
    """(first, stop) of the instants within `fields` periods and a half of each instant."""
    reach = fields * period + period / 2
    return np.searchsorted(instants, instants - reach, "left"), np.searchsorted(instants, instants + reach, "right")


def _tracked_at(instants, k, period, radius, windows):
    """The k-th instant's tracked position: the near fit where it holds the neighbourhood, else the wide one."""
    near, wide = (slice(low[k], high[k]) for low, high in windows)
    centre, coherent = _fit_window(instants[near], instants[k], period, radius)
    if coherent:
        return centre
    return _fit_window(instants[wide], instants[k], period, radius)[0]


def tracked_position(instants, instant, period, radius):
    """`instant`'s tracked position: the near fit where it holds the field's neighbourhood, else the wide one."""
    centre, coherent = _robust_fit(instants, instant, period, radius, WOW_TRACK_NEAR_FIELDS)
    if coherent:
        return centre
    return _robust_fit(instants, instant, period, radius, WOW_TRACK_FIELDS)[0]


def _robust_fit(instants, instant, period, radius, fields):
    """(the fit's position at `instant`, whether it holds the field, its two neighbours and `WOW_TRACK_SHARE`)."""
    return _fit_window(instants[np.abs(instants - instant) <= fields * period + period / 2], instant, period, radius)


def _fit_window(window, instant, period, radius):
    """`_robust_fit` on the instants of its window."""
    near = window.astype(np.float64)
    index = np.round((near - instant) / period)
    if len(np.unique(index)) < 3:
        return float(np.median(near - index * period)), False
    keep = _consensus(index, near, radius)
    fitted = np.polyval(np.polyfit(index[keep], near[keep], min(2, len(np.unique(index[keep])) - 1)), index)
    held = np.abs(fitted - near) <= radius
    coherent = bool(np.all(held[np.abs(index) <= 1])) and held.sum() >= WOW_TRACK_SHARE * len(near)
    return float(fitted[index == 0][0]), coherent


def _consensus(index, positions, radius):
    """The positions within `radius` of the quadratic through three of them that the most lie within it of."""
    triples, bases = _triple_bases(tuple(index))
    y = positions[triples]
    predicted = sum(y[:, [k]] * bases[k] for k in range(3))
    held = np.abs(predicted - positions) <= radius
    counts = held.sum(axis=1)
    misses = np.where(held, np.abs(predicted - positions), 0.0).sum(axis=1)
    best = np.lexsort((misses, -counts))[0]
    return held[best]


@functools.lru_cache(maxsize=256)
def _triple_bases(index):
    """(the triples of distinct field indices, each one's three Lagrange bases at `index`), kept per index pattern: a
    steady train's windows share one pattern, so a field's fit reads them without rebuilding them."""
    index = np.asarray(index)
    triples = np.asarray(list(combinations(range(len(index)), 3)))
    x = index[triples]
    distinct = (x[:, 0] != x[:, 1]) & (x[:, 1] != x[:, 2]) & (x[:, 0] != x[:, 2])
    triples, x = triples[distinct], x[distinct]
    return triples, tuple(_lagrange(x, k, index) for k in range(3))


def _lagrange(x, k, at):
    """The `k`-th Lagrange basis of each row's three nodes `x`, read at `at`."""
    i, j = [m for m in range(3) if m != k]
    return (at - x[:, [i]]) * (at - x[:, [j]]) / ((x[:, [k]] - x[:, [i]]) * (x[:, [k]] - x[:, [j]]))


def aligned_profile(envelope, instants, half):
    """The mean of the envelope within `half` samples of each glitch, its peak in the middle (wow does not blur it)."""
    padded = np.pad(envelope, half)
    return np.mean([padded[slice(i, i + 2 * half)] for i in instants], axis=0)


def _located(instants, before, after, period):
    """`detect`'s result, or None with no glitch located."""
    return (instants, before, after, period) if len(instants) else None


def burg(samples, order):
    """Prediction coefficients [1, a1..ap] by Burg's method (the forward and backward errors' harmonic mean).

    The errors are updated in place in two buffers that shrink by a sample a step, and the coefficients in place in
    one array: every product and sum is the one the allocating form computed, in the same order, so the result is
    identical to the bit (tests/unit/test_buzz_repair_speed.py) at a fifth less time. With numba the same steps run
    compiled (`burg_kernel`, bit-identical, 3.6x faster on a 1280-order window of 8.5k samples).
    """
    forward_all, backward_all = samples[1:].astype(np.float64), samples[:-1].astype(np.float64)
    if burg_kernel.kernel is not None:
        return burg_kernel.kernel(forward_all, backward_all, order)
    count = len(forward_all)
    scaled_backward, scaled_forward = np.empty(count), np.empty(count)
    coefficients = np.zeros(order + 1)
    coefficients[0] = 1.0
    for step in range(order):
        size = count - step
        forward, backward = forward_all[step:], backward_all[:size]
        energy = float(forward @ forward + backward @ backward)
        reflection = -2.0 * float(forward @ backward) / energy if energy > 0.0 else 0.0
        head = coefficients[: step + 2]
        head += reflection * head[::-1]
        np.multiply(backward, reflection, out=scaled_backward[:size])
        np.multiply(forward, reflection, out=scaled_forward[:size])
        forward += scaled_backward[:size]
        backward += scaled_forward[:size]
    return coefficients


def burg_janssen(samples, start, stop):
    """Refills samples[start:stop] in place by gap-wise Burg Janssen; False when the context is short."""
    low, high = start - BURG_CONTEXT, stop + BURG_CONTEXT
    if low < 0 or high > len(samples):
        return False
    window = samples[low:high].astype(np.float64)
    inner = slice(BURG_CONTEXT, BURG_CONTEXT + stop - start)
    window[inner] = 0.0
    for _ in range(BURG_ITERATIONS):
        window[inner] = _lsar(window, BURG_CONTEXT, stop - start, burg(window, BURG_ORDER))
    samples[start:stop] = window[inner]
    return True


def fill_gaps(samples, instants, before, after):
    """Every glitch refilled: LSAR first, then, for gaps over `LSAR_MAX_SAMPLES`, gap-wise Burg Janssen.

    Burg's 4096-sample context spans five or six fields, so it is read only once LSAR has taken the glitches out of
    it; on the raw train it learned the neighbouring glitches and left the buzz 4 dB down.
    """
    for instant in instants:
        janssen(samples, instant - before, instant + after)
    if before + after > LSAR_MAX_SAMPLES:
        for instant in instants:
            burg_janssen(samples, instant - before, instant + after)


def fill_gap(samples, start, stop):
    """LSAR for a gap of `LSAR_MAX_SAMPLES` or fewer, gap-wise Burg Janssen above."""
    if stop - start <= LSAR_MAX_SAMPLES:
        return janssen(samples, start, stop)
    return burg_janssen(samples, start, stop)


def janssen(samples, start, stop, iterations=JANSSEN_ITERATIONS):
    """Refills samples[start:stop] in place by Janssen's iterated LSAR interpolation; False when the context is short."""
    gap = stop - start
    order = 3 * gap + 2
    context = max(CONTEXT_FACTOR * order, MIN_CONTEXT)
    order = min(order, (2 * context + gap) // 3)
    low, high = start - context, stop + context
    if low < 0 or high > len(samples):
        return False
    window = samples[low:high].astype(np.float64)
    inner = slice(context, context + gap)
    window[inner] = 0.0
    for _ in range(iterations):
        window[inner] = _lsar(window, context, gap, _ar_coefficients(window, order))
    samples[start:stop] = window[inner]
    return True


def _lsar(window, start, gap, coefficients):
    """The least-squares AR fill of window[start:start + gap] for the given prediction coefficients."""
    order = len(coefficients) - 1
    piece = window[slice(start - order, start + gap + order)].copy()
    unknown = slice(order, order + gap)
    piece[unknown] = 0.0
    known = np.convolve(piece, coefficients)[slice(order, order + gap + order)]
    column = np.zeros(gap + order)
    column[: order + 1] = coefficients
    inside, index, ridge = _lsar_layout(gap, order)
    on_unknown = np.where(inside, column[index], 0.0)
    normal = on_unknown.T @ on_unknown + ridge
    return np.linalg.solve(normal, -on_unknown.T @ known)


@functools.lru_cache(maxsize=64)
def _lsar_layout(gap, order):
    """`_lsar`'s banded layout for one (gap, order): which cells hold a coefficient, which one, and the ridge.

    They depend only on the shape, so each glitch's 50 iterations (and every glitch of a train) read them once.
    """
    rows = np.arange(gap + order)[:, None] - np.arange(gap)[None, :]
    return (rows >= 0) & (rows <= order), np.clip(rows, 0, order), 1e-9 * np.eye(gap)


def field_indices(instants, period):
    """Each glitch's field, counted from the first: the whole fields between neighbours, so a skipped field counts."""
    if not len(instants):
        return np.zeros(0, dtype=np.int64)
    steps = np.maximum(np.rint(np.diff(instants) / period), 1).astype(np.int64)
    return np.concatenate([[0], np.cumsum(steps)])


def _frames(instants, fields):
    """(first, second) glitch of every frame whose two fields were both located: an even field and the one after."""
    pairs = np.flatnonzero((fields[:-1] % 2 == 0) & (np.diff(fields) == 1))
    return np.stack([instants[pairs], instants[pairs + 1]], axis=1) if len(pairs) else np.zeros((0, 2), dtype=np.int64)


def _quiet_frames(signal, instants, fields, half, period):
    """Each head's aligned windows around its glitch in the quietest frames, or None when there are too few.

    A frame is two fields, one switch from each head (the head is the field's parity); its level is read between its
    first glitch and the next frame; `fields` are counted over the whole train, as `keep_programme` counts them.
    Only frames at most `TEMPLATE_QUIET_SHARE` of the glitch's own peak count.
    """
    keep = instants + int(2 * period) <= len(signal)
    frames = _frames(instants[keep], fields[keep])
    if len(frames) < TEMPLATE_MIN_FRAMES:
        return None
    levels = _frame_levels(signal, frames, half, period)
    quiet = np.flatnonzero(levels <= TEMPLATE_QUIET_SHARE * _glitch_peak(signal, frames, half))
    if len(quiet) < TEMPLATE_MIN_FRAMES:
        return None
    take = int(np.clip(len(frames) // 4, TEMPLATE_MIN_FRAMES, TEMPLATE_MAX_FRAMES))
    chosen = frames[quiet[np.argsort(levels[quiet])][:take]]
    return [np.stack([signal[slice(i - half, i + half)] for i in chosen[:, head]]) for head in (0, 1)]


def _frame_levels(signal, frames, half, period):
    """Programme RMS across both fields, excluding each head's glitch window."""
    levels = []
    for first, second in frames:
        left = signal[slice(first + half, second - half)]
        right = signal[slice(second + half, first + int(2 * period) - half)]
        levels.append(np.sqrt(np.mean(np.concatenate((left, right)) ** 2)))
    return np.array(levels)


def _glitch_peak(signal, frames, half):
    """The glitch's own peak, free of programme: the larger head's peak of the median of its aligned windows."""
    return max(
        float(np.max(np.abs(np.median(np.stack([signal[slice(i - half, i + half)] for i in column]), axis=0)))) for column in frames.T
    )


def subtract_template(signal, instants, sample_rate, period):
    """Subtracts, in place, each head's median quiet-frame waveform at each of its glitches; False when too few.

    The template spans one frame, locked to the field instants (VERIFIED.md 8), so a difference between the two
    heads' transients, which repeats every two fields, is taken too. Each glitch's head is its field's parity over
    the whole train, so a glitch dropped within `TEMPLATE_HALF_S` of an end does not swap the heads.
    """
    half = max(1, int(TEMPLATE_HALF_S * sample_rate))
    inside = (instants >= half) & (instants + half <= len(signal))
    usable, fields = instants[inside], field_indices(instants, period)[inside]
    heads = _quiet_frames(signal, usable, fields, half, period)
    if heads is None:
        return False
    templates = [np.median(windows, axis=0) for windows in heads]
    for field, instant in zip(fields, usable):
        signal[slice(instant - half, instant + half)] -= templates[field % 2]
    return True


def repair(signal, start, end, sample_rate, template=False, rates=FIELD_RATES_HZ):
    """The change that repairs the glitch train in signal[start:end] (the amount to subtract), or None without one."""
    found = detect(signal[start:end], sample_rate, rates)
    if found is None:
        return None
    instants, before, after, period = found
    original = np.asarray(signal, dtype=np.float64)
    if not _finite_around(original, start, end, before + after):
        return None
    repaired = original.copy()
    instants = instants + start
    judged = np.ones(len(instants), dtype=bool)
    if template and subtract_template(repaired, instants, sample_rate, period):
        judged = _left_by_template(repaired, start, end, instants, before, after)
    unfilled = repaired.copy()
    fill_gaps(repaired, instants[judged], before, after)
    keep_programme(repaired, unfilled, instants, before, after, period, train=(original, judged))
    return signal[start:end] - repaired[start:end]


def _finite_around(signal, start, end, gap):
    """Whether every sample the fills and the flank levels may read around signal[start:end] is finite.

    The fills read context beyond the span (`BURG_CONTEXT`, or LSAR's), so a sample that is not finite there would
    stop the LSAR solve or carry into a Burg fill; the span is then left as it is, as `detect` leaves one.
    """
    margin = max(BURG_CONTEXT, CONTEXT_FACTOR * (3 * gap + 2), MIN_CONTEXT, PROGRAMME_FLANK_GAPS * gap) + gap
    return bool(np.all(np.isfinite(signal[slice(max(0, start - margin), end + margin)])))


def keep_programme(repaired, unfilled, instants, before, after, period, train=None):
    """Puts back, in place, the audio under each judged glitch whose fill reads as programme (`programme_fields`).

    The audio put back is `unfilled`, the audio before the fill: in template mode the template is already taken from
    it, so a refused field undoes only the interpolation, which is what costs programme (round 8); the template's
    median waveform, the same at every field of its head, stays subtracted.

    `instants` is the whole detected train, so each field's head comes from the dense train (round 9: counted over
    a sparse one, a long gap's rint(gap / period) slips a field once the period is off by over half a field across
    it, and every later head flips). `train` is (the audio before any repair, which glitches were filled): every
    field's whole change against that audio (the template's, or the template's and the fill's) builds its head's
    median, and only the filled ones are judged; without it every glitch was filled from `unfilled`. A head with
    fewer than `MIN_FIELDS` fields is never refused.
    """
    reference, judged = train if train is not None else (unfilled, np.ones(len(instants), dtype=bool))
    changes = _changes(reference - repaired, instants, before, after)
    levels = flank_levels(unfilled, instants, before, after)
    refused = programme_fields(changes, field_heads(instants, period), levels) & judged
    for instant in instants[refused]:
        gap = slice(max(0, instant - before), instant + after)
        repaired[gap] = unfilled[gap]


def field_heads(instants, period):
    """Each glitch's head, the parity of its field counted over the dense train it was detected in."""
    return field_indices(instants, period) % 2


def flank_levels(samples, instants, before, after):
    """Each glitch's programme level: the RMS of the quieter of its two flanks, `PROGRAMME_FLANK_GAPS` gaps wide."""
    width = PROGRAMME_FLANK_GAPS * (before + after)
    padded = np.pad(np.asarray(samples, dtype=np.float64), (width + before, width + after))
    levels = np.zeros(len(instants))
    for row, instant in enumerate(instants):
        centre = instant + width + before
        ahead = padded[slice(centre - before - width, centre - before)]
        behind = padded[slice(centre + after, centre + after + width)]
        levels[row] = min(np.sqrt(np.mean(ahead**2)), np.sqrt(np.mean(behind**2)))
    return levels


def _changes(change, instants, before, after):
    """Each glitch's change over its gap, one row per glitch (zero past the signal's ends)."""
    padded = np.pad(change, (before, after))
    return np.stack([padded[slice(i, i + before + after)] for i in instants]) if len(instants) else np.zeros((0, before + after))


def programme_fields(changes, heads, levels=None):
    """Whether each field's change reads as programme rather than its head's glitch, by head (`PROGRAMME_*`).

    `levels` (`flank_levels`) widens each test by the fill error the programme around the gap allows; a head with
    fewer than `MIN_FIELDS` fields refuses nothing.
    """
    levels = np.zeros(len(changes)) if levels is None else np.asarray(levels, dtype=np.float64)
    refused = np.zeros(len(changes), dtype=bool)
    for head in (0, 1):
        members = np.flatnonzero(heads == head)
        if len(members) >= MIN_FIELDS:
            refused[members] = _off_template(changes[members], _allowance(levels[members], changes.shape[1]))
    return refused


def _allowance(levels, length):
    """The fill error each field's programme allows, over its head's median level (`PROGRAMME_INTERP_SHARE`)."""
    return PROGRAMME_INTERP_SHARE * np.sqrt(length) * np.maximum(levels - np.median(levels), 0.0)


def _off_template(changes, allowance):
    """`programme_fields` for one head's changes against their median, the template."""
    template = np.median(changes, axis=0)
    energy = float(template @ template)
    if not np.isfinite(energy) or energy <= 0.0:
        return np.zeros(len(changes), dtype=bool)
    norm = np.sqrt(energy)
    scale, shape = _best_fit(changes, template, energy)
    size = np.linalg.norm(changes, axis=1)
    off_shape = shape > np.maximum(PROGRAMME_SHAPE_RATIO * np.median(shape), PROGRAMME_SHAPE_SHARE * norm) + allowance
    return (scale * norm < -allowance) | off_shape | (size > PROGRAMME_SIZE_RATIO * norm + allowance)


def _best_fit(changes, template, energy):
    """Each change's (scale, distance) against the template moved by up to `PROGRAMME_SHIFT` samples, the closest.

    A glitch located a sample off its head's median reads, on a ringing glitch, as pointing against it; in template
    mode those are exactly the fields the template leaves to interpolation (round 9). A change the unmoved template
    explains on its own keeps the unmoved scale, so an inverted one is still refused (rounds 10-12). Each moved
    template is scaled by its own energy (round 12); the unmoved scale yields where a shift fits clearly closer (round 13).
    """
    shifted = np.stack([_shift(template, step) for step in range(-PROGRAMME_SHIFT, PROGRAMME_SHIFT + 1)])
    energies = (shifted * shifted).sum(axis=1)
    scales = changes @ shifted.T / np.where(energies > 0.0, energies, 1.0)
    shapes = np.linalg.norm(changes[:, None, :] - scales[:, :, None] * shifted[None, :, :], axis=2)
    best = np.argmin(shapes, axis=1)
    rows = np.arange(len(changes))
    unmoved = scales[:, PROGRAMME_SHIFT]
    closest = shapes[rows, best]
    explained = _explained(changes, shapes[:, PROGRAMME_SHIFT], energy) & ~_yields(shapes, best)
    return np.where(explained, unmoved, scales[rows, best]), closest


def _yields(shapes, best):
    """Changes the template moved earlier fits `PROGRAMME_UNMOVED_RATIO` times closer than the unmoved one (round 13).

    Near fs/2 a sample's move is nearly an inversion, so the two differ only at the window's edge. A glitch located
    a sample early fits the earlier median exactly; one a sample late is left to the unmoved sign, so an opposite
    transient on a median ringing at fs/2 is still refused (round 10), which no distance tells from a late glitch.
    """
    closer = shapes[:, PROGRAMME_SHIFT] > PROGRAMME_UNMOVED_RATIO * shapes[np.arange(len(best)), best]
    return closer & (best < PROGRAMME_SHIFT)


def _explained(changes, residual, energy):
    """Changes the unmoved template explains to within `PROGRAMME_SHAPE_SHARE` of their own size, when that size is at
    least `PROGRAMME_SHAPE_SHARE` of the template's (round 12: a small change is not forced onto the unmoved sign)."""
    size = np.linalg.norm(changes, axis=1)
    return (residual <= PROGRAMME_SHAPE_SHARE * size) & (size >= PROGRAMME_SHAPE_SHARE * np.sqrt(energy))


def _shift(template, step):
    """The template moved `step` samples later, zero-filled."""
    moved = np.roll(template, step)
    moved[slice(None, step) if step > 0 else slice(len(moved) + step, None)] = 0.0
    return moved


def _left_by_template(repaired, start, end, instants, before, after):
    """Which glitches whose core still stands out once the template is subtracted; only those are interpolated.

    Interpolation replaces the programme under a glitch with a prediction of it, which costs programme where the
    programme is loud; where the template took the glitch, the programme under it stays as it was.
    """
    envelope = outlier_envelope(repaired[start:end])
    left = [
        float(np.max(envelope[slice(max(0, i - start - before), max(1, i - start + after))], initial=0.0)) >= LOCATE_MIN for i in instants
    ]
    return np.asarray(left, dtype=bool)


def _rates(span):
    """The field rates to search: the event's own when it names one, else both standards."""
    rate = span.meta.get("field_hz") or span.meta.get("field_rate_hz")
    return (float(rate),) if rate else FIELD_RATES_HZ


def _estimate(signal, start, end, sample_rate, span, template=None):
    """`defect_span_apply.patch`'s estimate for one buzz span's channel (`template` None reads the config key)."""
    template = TWO_PASS_BUZZ_TEMPLATE if template is None else template
    return repair(signal, start, end, sample_rate, template=template, rates=_rates(span))


def pool_width(found, sample_rate):
    """How many processes estimate side by side: 1 under `POOL_MIN_S` of span audio, else the most jobs one span has."""
    if sum((span.end - span.start) * len(span.channels) for span in found) < POOL_MIN_S * sample_rate:
        return 1
    block = max(1, int(round(defect_span_apply.BLOCK_S * sample_rate)))
    jobs = max(len(span.channels) * -(-(span.end - span.start) // block) for span in found)
    return max(1, min(MAX_WORKERS, os.cpu_count() or 1, jobs))


@contextlib.contextmanager
def _mapper(width):
    """`(map, width)` to estimate with: the builtin `map`, or a process pool's `map` over `width` workers."""
    if width < 2:
        yield map, 1
        return
    with ProcessPoolExecutor(max_workers=width) as pool:
        yield pool.map, width


def apply_when_needed(source_wav, audio_dir, strategy=None):
    """Repairs the head-switch buzz in the defect map's buzz spans; returns the new path, or the input untouched."""
    if not TWO_PASS_BUZZ_REPAIR:
        return source_wav
    try:
        return _apply(source_wav, audio_dir, defect_span_apply.load(strategy))
    except STAGE_FAILURES as exc:
        reraise_unrecoverable(exc)
        log_msg(f"    [Buzz Repair] Skipped after failure: {exc}", level="WARNING")
        return source_wav


def _apply(source_wav, audio_dir, defect_map):
    """The repair on the map's buzz spans; the input when there are none or none changed."""
    found = defect_span_apply.spans_in_file(defect_map, "buzz", source_wav)
    if not found:
        log_msg("    [Buzz Repair] Skipped: no buzz span in the defect map.")
        return source_wav
    output_dir = Path(audio_dir) / "buzz_repair"
    output_dir.mkdir(parents=True, exist_ok=True)
    target = stage_output(output_dir, "debuzzed", source_wav)
    # The template key is read here and handed to every worker, so a worker's own import cannot read another value.
    estimate = functools.partial(_estimate, template=TWO_PASS_BUZZ_TEMPLATE)
    with _mapper(pool_width(found, _sample_rate(source_wav))) as (mapper, width):
        changed = defect_span_apply.patch(source_wav, target, found, estimate, defect_span_apply.context_samples(source_wav), mapper, width)
    if not changed:
        target.unlink(missing_ok=True)
        log_msg(f"    [Buzz Repair] Skipped: no field-locked glitch train in {len(found)} span(s).")
        return source_wav
    log_msg(f"    [Buzz Repair] Repaired {changed} of {len(found)} buzz span(s).")
    return target


def _sample_rate(path):
    """The file's sample rate."""
    return sf.info(str(path)).samplerate
