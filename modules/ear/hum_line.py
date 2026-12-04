"""Ear reading of audible mains hum: `dsp.hum_line_margin_db` and its one-sided `dsp.hum_line_excess_db`.

No other ear reading judges hum present in a file. The hiss family weighs a band by w(f) (5e-18 at 50 Hz) and reads its
summaries from 1 kHz, the gap readings drop tonal bins, and the NMR's bands start at 50 Hz with their first bin at
64.6 Hz (44.1 kHz) or 70.3 Hz (48 kHz), so a 50 Hz line falls in no band (v151_v2_confirm/EAR_LOWFREQ_BLINDSPOT.md).
At 50-240 Hz audibility is absolute: the programme's spread excitation sits 10-40 dB under the threshold in quiet in
the quiet stretches of every measured set (HUM_AUDIBILITY.md), so this reading leaves masking out and reads each
line against ISO 226:2003 at its own frequency, the lenient side of Terhardt's curve by about 4 dB.

Each side plays at ear v4's critical level (`hiss_floor.L_CRIT_DB`: its own loud frames at 75 dB SPL, or the
calibrated listener's 86.8). The file is read in 2 s Hann stretches every 1 s at 2 kHz (0.5 Hz bins). A stretch holds
a line at a bin that is a local peak whose +-3-bin lobe stands 3 dB over 7 times the mean of its +-6 Hz ring (1.5 Hz
left out); the line's power there is the lobe less that ring. For each mains family (50 and 60 Hz) the measured
fundamental f0' is voted: every quiet stretch's held peak within +-5 % of h1, and of h2 halved, is a vote, and f0' is
the median of the votes agreeing (+-0.5 %, at least 0.25 Hz) with the most-voted one. The voted f0' stands only when
its cluster comes from at least a quarter of the quiet stretches and two of h1-h4 at k * f0' are steady lines; else
the nominal family stands on the same two-harmonic test; failing both, the voted (else nominal) f0' stands on a single
steady line at k <= 4 held in half the quiet stretches with no level slack, when f0' sits within +-0.5 % of 50, 60 Hz
or their 25/24 and 24/25 PAL speed-ups (62.5, 52.08, 57.6, 48 Hz); else the family reads no line (the -30 dB floor).
The side's video line whine, where the scan's whole-file search calls one at 15625 or 15734 Hz 6 dB over the other
rate, names its standard: a single-path f0 within +-1 Hz of the other standard's mains is refused, and one within
+-1 Hz of its own takes the 1.5 dB level slack (HUM_LINE_WHINE.md).
A steady line is held in more than a quarter of the stretches, 80 % of its held peaks sit within 0.5 % (at least a
bin) of their median, and its level varies no more than its ring's plus 1.5 dB (2 dB for h3/h4 on a coarse side):
a programme partial follows the programme.
Each steady harmonic reads the median power of the stretches holding it, weighted by their share s, in full from
s = 0.5 and ramped linearly to none at s = 0.25. The margin is that level in dB SPL less ISO 226 at the line's
frequency, never under -30 dB; the file's margin is the most audible line's. A side with fewer than 10 quiet
stretches (about 35 s) is flagged `meta.hum_line_coarse`: its shares move in steps of 1/n.

Until 2026-12-04 the median ran over every stretch with the unheld ones at -200 dB and f0' needed h1 or h2 held in
half the stretches: a noise redraw that moved one stretch across that switch moved the margin 100 dB or more
(v151_v2_confirm/HUM_LINE_JITTER.md). The ungated vote that replaced it let a few programme peaks set f0' and h3/h4
lock onto partials at 195-250 Hz (IA outputs audible 9 -> 22, HUM_LINE_CONTINUOUS.md); the gates are
HUM_LINE_GATED.md's. The single-line path and the coarse h3/h4 slack (HUM_LINE_SINGLE.md) read mtv's lone 50 Hz,
229-out's 62.5 Hz family and yt's 61.5 Hz h4, which the two-harmonic gate missed; a +-1 % ratio window also admitted
three unverified outputs, and a 2 dB slack on h2 a 51.75 Hz series.

Memory (2026-12-05): a 3-4 h side holds no n x n vote matrix and no spectra of its loud stretches; a stretch at or
under `MIN_LEVEL_DBFS` (a mute) leaves the quiet quantile.

Pending the ear's confirmation (AGENTS.md section 3): scored and stored on every card, read by no grid, guard or loop.
"""

from dataclasses import dataclass

import numpy as np
import scipy.signal

from modules import crt_line
from modules.ear import auditory, hiss_floor

FAMILIES_HZ = (50.0, 60.0)
HARMONICS = (1, 2, 3, 4)
# ISO 226:2003 threshold in quiet (dB SPL), interpolated on log frequency, clamped at 20-250 Hz.
ISO_226_HZ = (20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0)
ISO_226_DB = (78.5, 68.7, 59.5, 51.1, 44.0, 37.5, 31.5, 26.5, 22.1, 17.9, 14.4, 11.4)
READ_RATE = 2000
STRETCH = 2 * READ_RATE
HOP = READ_RATE
QUIET_FRACTION = 0.3
# Where a line's measured frequency may sit, and how closely it is then read.
FIND_REL = 0.05
READ_REL, READ_MIN_HZ = 0.005, 0.5
LOBE_BINS = 3
RING_HZ, RING_GAP_HZ = 6.0, 1.5
LINE_MIN_OVER_RING_DB = 3.0
# A line held in this share of the quiet stretches reads in full; at ONSET_SHARE or under, it reads nothing.
STEADY_SHARE, ONSET_SHARE = 0.5, 0.25
# A margin never reads under this (no line, or one far under the threshold): a continuous floor, not -110.
MARGIN_FLOOR_DB = -30.0
# f0' is voted from these harmonics; votes within +-READ_REL (at least F0_VOTE_HZ) of each other agree.
F0_HARMONICS = (1, 2)
F0_VOTE_HZ = 0.25
# A family needs this many harmonics held as steady lines at the voted (else nominal) f0.
MIN_HARMONICS = 2
# A steady line holds this share of its peaks within STEADY_REL of its frequency (at least a bin) of their median,
# and its level varies no more than its ring's
# plus this slack (dB std over the held stretches).
STEADY_REL, STEADY_FREQ_SHARE, LEVEL_SLACK_DB = 0.005, 0.8, 1.5
# Under this many quiet stretches the held share moves in steps of 1/n or more: the reading is flagged coarse, and the
# ring's level std over so few stretches (0.2-1.8 dB) reads tight, so the slack widens (HUM_LINE_SINGLE.md).
COARSE_STRETCHES = 10
# It widens on h3/h4 only (lines from COARSE_SLACK_MIN_HZ): a 2 dB slack on h2 let 129-out's 51.75 Hz series pass.
COARSE_LEVEL_SLACK_DB, COARSE_SLACK_MIN_HZ = 2.0, 140.0
# One steady line alone confirms a fundamental within +-SINGLE_REL of a mains frequency or its 25/24 and 24/25 PAL
# speed-up (60 x 25/24 = 62.5 Hz): held in SINGLE_SHARE of the quiet stretches, its level no less steady than its ring.
SINGLE_F0_HZ = (50.0, 60.0, 62.5, 1250.0 / 24.0, 57.6, 48.0)
SINGLE_REL, SINGLE_SHARE, SINGLE_SLACK_DB = 0.005, 0.5, 0.0
# The video line whine names the tape's standard (HUM_SINGLE_VERIFY.md, HUM_LINE_WHINE.md). The scan's whole-file search
# (`crt_line`, `crt_detect_mode: welch`) must call a line within +-WHINE_BIN_HZ of a rate (its own wander: mtv's PAL
# whine sits at 15633 Hz), WHINE_OVER_DB over the other rate's strongest bin. A single-path f0 within +-STANDARD_HZ of
# 50 is PAL, of 60 NTSC (the PAL speed-ups stay unmapped): under the other standard's whine it is refused, under its
# own it takes LEVEL_SLACK_DB.
LINE_RATE_STANDARDS = {15625.0: 50.0, 15734.0: 60.0}
WHINE_OVER_DB, WHINE_BIN_HZ, STANDARD_HZ = 6.0, 30.0, 1.0
# A side at or under this RMS (dBFS) reads no line (digital silence); a stretch at or under it (a mute, the leader)
# is left out before the quiet quantile, so it never dilutes the held shares.
MIN_LEVEL_DBFS = -90.0
# Stretches (and samples, x STRETCH) per block: a 4 h side's spectra are read without materialising them all.
BLOCK_STRETCHES = 512
NAMES = ("hum_line_margin_db", "hum_line_excess_db")


@dataclass(frozen=True)
class Spectra:
    """One side's quiet stretches: bin frequencies and their power (stretches x bins, mean-square scaled)."""

    freqs: np.ndarray
    power: np.ndarray


def iso226_threshold_db(freq_hz):
    """ISO 226:2003's threshold in quiet at `freq_hz` (dB SPL)."""
    return float(np.interp(np.log(freq_hz), np.log(ISO_226_HZ), ISO_226_DB))


def spl_offset_db(mono):
    """dB to add to a mean-square dBFS so the side's loud frames play at the critical level."""
    return float(hiss_floor.L_CRIT_DB - 10.0 * np.log10(auditory.loud_frame_power(mono[:, np.newaxis])))


def _blocks(count):
    """Slices of `BLOCK_STRETCHES` over `count` rows."""
    return [slice(start, start + BLOCK_STRETCHES) for start in range(0, count, BLOCK_STRETCHES)]


def stretch_levels(stretches):
    """Each stretch's mean square, block by block (row by row the same sums as over the whole array)."""
    return np.concatenate([np.mean(stretches[rows] ** 2, axis=1) for rows in _blocks(len(stretches))])


def quiet_rows(level):
    """Indices of the quietest `QUIET_FRACTION` of the stretches over `MIN_LEVEL_DBFS`; empty when none is.

    A digitally silent stretch (a mute, the leader) would otherwise take a quiet slot and dilute every held share.
    """
    live = level > 10.0 ** (MIN_LEVEL_DBFS / 10.0)
    if not np.any(live):
        return np.flatnonzero(live)
    return np.flatnonzero(live & (level <= np.quantile(level[live], QUIET_FRACTION)))


def _stretch_power(stretches, rows):
    """The mean-square scaled power spectra of the stretches `rows`, computed a block at a time."""
    window = np.hanning(STRETCH)
    scale = 2.0 / (STRETCH * np.sum(window**2))
    return np.concatenate([scale * np.abs(np.fft.rfft(stretches[rows[block]] * window, axis=1)) ** 2 for block in _blocks(len(rows))])


def quiet_spectra(mono, rate):
    """The quietest `QUIET_FRACTION` of the 2 s stretches at `READ_RATE` that are not digitally silent; None when the
    side is too short or every stretch is silent. Only the quiet stretches' spectra are ever computed.
    """
    # The float64 copy lives only while it is resampled (to READ_RATE, 1/22 of it): a float32 side reads as before.
    low = scipy.signal.resample_poly(np.asarray(mono, dtype=np.float64), READ_RATE, int(rate))
    if len(low) < STRETCH:
        return None
    stretches = np.lib.stride_tricks.sliding_window_view(low, STRETCH)[::HOP]
    rows = quiet_rows(stretch_levels(stretches))
    if not rows.size:
        return None
    return Spectra(np.fft.rfftfreq(STRETCH, 1.0 / READ_RATE), _stretch_power(stretches, rows))


def _held_candidates(spectra, nominal_hz):
    """(fundamentals, stretch indices): each quiet stretch's held h1, and h2 halved, within +-`FIND_REL` of `nominal_hz`."""
    found, where = [], []
    for k in F0_HARMONICS:
        peaks, _, held, _ = _held_peaks(spectra, k * nominal_hz, FIND_REL)
        found.append(spectra.freqs[peaks[held > 0]] / k)
        where.append(np.flatnonzero(held > 0))
    return np.concatenate(found), np.concatenate(where)


def voted_f0_hz(spectra, family_hz):
    """The most-voted held fundamental near `family_hz`, or None when its cluster holds under `ONSET_SHARE` of the stretches.

    A cluster set by a few programme peaks would otherwise carry h3 and h4 onto partials (HUM_LINE_CONTINUOUS.md).
    """
    candidates, where = _held_candidates(spectra, family_hz)
    if not candidates.size:
        return None
    tolerance = np.maximum(READ_REL * candidates, F0_VOTE_HZ)
    votes = vote_counts(candidates, tolerance)
    best = candidates[np.lexsort((np.abs(candidates - family_hz), -votes))[0]]
    cluster = np.abs(candidates - best) <= max(READ_REL * best, F0_VOTE_HZ)
    if np.unique(where[cluster]).size < ONSET_SHARE * len(spectra.power):
        return None
    return float(np.median(candidates[cluster]))


def _first_true(size, predicate, count):
    """Per query (`count` of them), the first index in 0..`size` where the monotone `predicate(indices)` holds (`size`
    when it never does): a vectorised bisection, log2(`size`) passes."""
    low, high = np.zeros(count, dtype=np.int64), np.full(count, size, dtype=np.int64)
    while np.any(low < high):
        active = low < high
        middle = (low + high) // 2
        holds = predicate(np.minimum(middle, size - 1))
        low = np.where(active & ~holds, middle + 1, low)
        high = np.where(active & holds, middle, high)
    return low


def vote_counts(candidates, tolerance):
    """For each candidate i, how many candidates j have |c_i - c_j| <= tolerance_i, in O(n log n).

    The same floating-point test as the n x n difference matrix it replaces (1.2 GB on a 4 h side): fl(c_i - s_j) and
    fl(s_j - c_i) are each monotone over the sorted candidates s, so the agreeing j form one window found by bisection.
    """
    ordered = np.sort(candidates)
    size, count = len(ordered), len(candidates)
    first = _first_true(size, lambda j: candidates - ordered[j] <= tolerance, count)
    after = _first_true(size, lambda j: ordered[j] - candidates > tolerance, count)
    return np.maximum(after - first, 0)


def _two_harmonics(spectra, f0):
    """True when `MIN_HARMONICS` of h1-h4 at k * `f0` are steady lines."""
    return sum(steady_line(spectra, k * f0)[0] > 0 for k in HARMONICS) >= MIN_HARMONICS


def mains_ratio(f0):
    """True when `f0` sits within +-`SINGLE_REL` of a mains frequency or its PAL speed-up (`SINGLE_F0_HZ`)."""
    return bool(np.min(np.abs(np.asarray(SINGLE_F0_HZ) / f0 - 1.0)) <= SINGLE_REL)


def single_line(spectra, f0, slack_db=SINGLE_SLACK_DB):
    """True when one of h1-h4 at k * `f0` is held in `SINGLE_SHARE` of the quiet stretches as a steady line within
    `slack_db` of its ring's level spread (mtv's lone 50 Hz h1, 229-out's 125 Hz h2 of a 62.5 Hz family:
    HUM_GATED_LOSSES.md).
    """
    for k in HARMONICS:
        peaks, power, held, ring = _held_peaks(spectra, k * f0, READ_REL, READ_MIN_HZ)
        on = held > 0
        if np.mean(held) >= SINGLE_SHARE and is_steady(spectra.freqs[peaks[on]], power[on], ring[on], k * f0, slack_db):
            return True
    return False


def f0_standard(f0):
    """The mains (50.0 or 60.0) `f0` sits within +-`STANDARD_HZ` of, else None (62.5, 57.6, 52.08, 48 Hz stay unmapped)."""
    near = [mains for mains in FAMILIES_HZ if abs(f0 - mains) <= STANDARD_HZ]
    return near[0] if near else None


def single_slack_db(f0, standard):
    """The single path's level slack at `f0` under the whine's `standard` (mains Hz or None); None refuses the path.

    W: the whine names the other standard, refused. S: it names this one, `LEVEL_SLACK_DB` (mtv's 50 Hz sd 3.5 dB
    against its ring's 2.3). Else `SINGLE_SLACK_DB`.
    """
    own = f0_standard(f0)
    if standard is None or own is None:
        return SINGLE_SLACK_DB
    return LEVEL_SLACK_DB if own == standard else None


def _single_mains_line(spectra, f0, standard=None):
    """True when `f0` sits at a mains ratio the whine does not refuse and holds a single steady line."""
    slack = single_slack_db(f0, standard) if mains_ratio(f0) else None
    return slack is not None and single_line(spectra, f0, slack)


def _rate_level_db(level, freqs, rate_hz):
    """The strongest bin's level within +-`WHINE_BIN_HZ` of `rate_hz` (dB); -inf when no bin falls there."""
    near = np.abs(freqs - rate_hz) <= WHINE_BIN_HZ
    return float(np.max(level[near])) if np.any(near) else -np.inf


def _whine_rate(found):
    """The rate (of `LINE_RATE_STANDARDS`) the scan's whole-file search `found` calls a line within +-`WHINE_BIN_HZ` of,
    else 0.0."""
    nominal = crt_line.verdict(found, tuple(LINE_RATE_STANDARDS))
    return nominal if nominal and abs(found.hz - nominal) <= WHINE_BIN_HZ else 0.0


def _whine_search(mono, rate):
    """(the averaged spectrum, computed once, or None; the rate `_whine_rate` calls on it, else 0.0)."""
    if len(mono) < crt_line.SEGMENT:
        return None, 0.0
    power, segments = crt_line.averaged_power(mono)
    return power, _whine_rate(crt_line.search_power(power, segments, rate))


def whine_standard(mono, rate):
    """The mains (50.0 PAL, 60.0 NTSC) the video line whine names, else None.

    The scan's whole-file search (`crt_line.search`) must call a line within +-`WHINE_BIN_HZ` of a rate (its verdict
    names the nearer rate of any line in 15450-15900 Hz: 284-out's 15826 Hz tone read NTSC), and that line must stand
    `WHINE_OVER_DB` over the other rate's strongest bin on the same averaged spectrum.
    """
    power, nominal = _whine_search(mono, rate)
    if not nominal:
        return None
    level = 10.0 * np.log10(power + crt_line.EPS)
    freqs = np.fft.rfftfreq(crt_line.SEGMENT, 1.0 / rate)
    other = next(hz for hz in LINE_RATE_STANDARDS if hz != nominal)
    over = _rate_level_db(level, freqs, nominal) - _rate_level_db(level, freqs, other)
    return LINE_RATE_STANDARDS[nominal] if over >= WHINE_OVER_DB else None


def _f0_candidates(spectra, family_hz):
    """The voted fundamental (when it stands) and the nominal one, in that order."""
    return [f0 for f0 in (voted_f0_hz(spectra, family_hz), family_hz) if f0 is not None]


def family_f0_hz(spectra, family_hz, standard=None):
    """The family's fundamental: the voted one when two harmonics hold at its multiples, else the nominal when two
    hold there; failing both, the voted (else nominal) one at a mains ratio that holds a single steady line under the
    whine's `standard` (`single_slack_db`); else None (the family reads no line).
    """
    candidates = _f0_candidates(spectra, family_hz)
    for f0 in candidates:
        if _two_harmonics(spectra, f0):
            return f0
    for f0 in candidates:
        if _single_mains_line(spectra, f0, standard):
            return f0
    return None


def _fundamentals(spectra, standard=None):
    """(family, measured fundamental or None) for every mains family."""
    return [(family, family_f0_hz(spectra, family, standard)) for family in FAMILIES_HZ]


def _line_power(row, freqs, peak):
    """(the line's power at bin `peak` of one stretch: its lobe less the ring's noise in as many bins; held; the ring).

    Held (1) where the bin is a local peak whose lobe clears its ring by 3 dB, else 0. A soft hold (linear in dB from
    0 to 3 dB) was tried: noise peaks then hold a third of the stretches and a line-free bed read +7 dB.
    """
    offset = np.abs(freqs - freqs[peak])
    ring = (2 * LOBE_BINS + 1) * np.mean(row[(offset <= RING_HZ) & (offset > RING_GAP_HZ)])
    lobe = float(np.sum(row.take(np.arange(peak - LOBE_BINS, peak + LOBE_BINS + 1))))
    local_peak = row[peak] > 0 and row[peak] >= max(row[peak - 1], row[peak + 1])
    held = local_peak and lobe >= ring * 10.0 ** (LINE_MIN_OVER_RING_DB / 10.0)
    return lobe - ring, float(held), float(ring)


def _held_peaks(spectra, line_hz, rel, min_hz=0.0):
    """Per quiet stretch: the strongest bin within +-max(`rel` * `line_hz`, `min_hz`), its line power, held flag, ring."""
    near = np.flatnonzero(np.abs(spectra.freqs - line_hz) <= max(rel * line_hz, min_hz))
    peaks = near[np.argmax(spectra.power[:, near], axis=1)]
    read = np.array([_line_power(row, spectra.freqs, peak) for row, peak in zip(spectra.power, peaks)]).reshape(-1, 3)
    return peaks, read[:, 0], read[:, 1], read[:, 2]


def weighted_median(values, weights):
    """The median of `values` with `weights` (the lower of two middles)."""
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, 0.5 * cumulative[-1])])


def steady_power(power, held):
    """The median line power over the held stretches, weighted by their share s of the quiet stretches.

    The weight is 1 from `STEADY_SHARE` and falls linearly to 0 at `ONSET_SHARE`.

    The old switch read a line held in half the stretches and dropped one held in a few less by 100 dB or more; the
    ramp moves the reading by 10 log10 of the weight instead, and leaves a programme partial held in a quarter of the
    quiet stretches or fewer at the floor.
    """
    weight = np.clip((np.mean(held) - ONSET_SHARE) / (STEADY_SHARE - ONSET_SHARE), 0.0, 1.0)
    return weighted_median(power, held) * weight if weight > 0 else 0.0


def _db(values):
    """10 log10 of `values`, floored at -300 dB."""
    return 10.0 * np.log10(np.maximum(values, 1e-30))


def is_steady(freqs, power, ring, line_hz, slack_db=LEVEL_SLACK_DB):
    """True when `STEADY_FREQ_SHARE` of the held stretches' peaks sit within `STEADY_REL` of `line_hz` (at least a bin)
    of their median, and the line's level
    varies no more than its ring's (plus `slack_db`): a mains line is steady, a programme partial follows the
    programme. Needs two held stretches.
    """
    if len(freqs) < 2:
        return False
    narrow = np.mean(np.abs(freqs - np.median(freqs)) <= max(STEADY_REL * line_hz, READ_MIN_HZ)) >= STEADY_FREQ_SHARE
    return bool(narrow and np.std(_db(power)) <= np.std(_db(ring)) + slack_db)


def level_slack_db(spectra, line_hz):
    """`COARSE_LEVEL_SLACK_DB` for an h3/h4 line (from `COARSE_SLACK_MIN_HZ`) on a coarse side (under
    `COARSE_STRETCHES` quiet stretches), else `LEVEL_SLACK_DB`.
    """
    coarse = len(spectra.power) < COARSE_STRETCHES and line_hz >= COARSE_SLACK_MIN_HZ
    return COARSE_LEVEL_SLACK_DB if coarse else LEVEL_SLACK_DB


def steady_line(spectra, line_hz):
    """(the line's share-weighted steady power at `line_hz`, 0 when it is not a steady line; the frequency read)."""
    peaks, power, held, ring = _held_peaks(spectra, line_hz, READ_REL, READ_MIN_HZ)
    on = held > 0
    if not is_steady(spectra.freqs[peaks[on]], power[on], ring[on], line_hz, level_slack_db(spectra, line_hz)):
        return 0.0, line_hz
    return max(steady_power(power, held), 0.0), line_hz


def line_margin_db(spectra, line_hz, offset_db):
    """(the line's steady level in dB SPL over ISO 226 at its frequency, at least `MARGIN_FLOOR_DB`; the frequency read)."""
    power, _ = steady_line(spectra, line_hz)
    margin = 10.0 * np.log10(power + 1e-30) + offset_db - iso226_threshold_db(line_hz)
    return max(MARGIN_FLOOR_DB, float(margin)), line_hz


def _audible_level(mono):
    """True when the side is louder than `MIN_LEVEL_DBFS` (digital silence reads no line)."""
    if not mono.size:
        return False
    step = BLOCK_STRETCHES * STRETCH
    total = sum(float(np.sum(np.square(block, dtype=np.float64))) for block in (mono[start:][:step] for start in range(0, mono.size, step)))
    rms = float(np.sqrt(total / mono.size))
    return 20.0 * np.log10(rms + 1e-20) > MIN_LEVEL_DBFS


def side_reading(mono, rate):
    """({nominal Hz: (margin dB, measured Hz)} for every family harmonic, coarse flag); ({}, False) for a silent or
    too short side. Coarse: fewer than `COARSE_STRETCHES` quiet stretches, so the held shares move in steps of 1/n.
    """
    mono = np.asarray(mono)
    spectra = quiet_spectra(mono, rate) if _audible_level(mono) else None
    if spectra is None:
        return {}, False
    offset = spl_offset_db(mono)
    fundamentals = _fundamentals(spectra, whine_standard(mono, rate))
    lines = {family * k: _family_line(spectra, family, f0, k, offset) for family, f0 in fundamentals for k in HARMONICS}
    return lines, len(spectra.power) < COARSE_STRETCHES


def side_lines(mono, rate):
    """{nominal Hz: (margin dB, measured Hz)} for every family harmonic; {} for a silent or too short side."""
    return side_reading(mono, rate)[0]


def _family_line(spectra, family, f0, k, offset):
    """Harmonic `k`'s (margin, Hz); the floor at the nominal multiple for a family that holds no confirmed line."""
    return (MARGIN_FLOOR_DB, family * k) if f0 is None else line_margin_db(spectra, k * f0, offset)


def side_margin(lines):
    """(the most audible line's margin, its measured Hz); (None, None) without lines."""
    if not lines:
        return None, None
    margin, line_hz = max(lines.values())
    return margin, line_hz


def _side_summary(mono, rate):
    """(margin, measured Hz, coarse 1.0 or 0.0) of one side."""
    lines, is_coarse = side_reading(mono, rate)
    return (*side_margin(lines), float(is_coarse))


def hum_entries(source, output, rate):
    """`card.file` entries `dsp.hum_line_margin_db` / `dsp.hum_line_excess_db`, the lines read and the coarse flags."""
    src_margin, src_hz, src_coarse = _side_summary(source, rate)
    out_margin, out_hz, out_coarse = _side_summary(output, rate)
    entries = {}
    for name, (src_value, out_value) in {
        "dsp.hum_line_margin_db": (src_margin, out_margin),
        "dsp.hum_line_excess_db": (hiss_floor.excess(src_margin), hiss_floor.excess(out_margin)),
    }.items():
        delta = None if src_value is None or out_value is None else out_value - src_value
        entries[name] = {"source": src_value, "output": out_value, "delta": delta}
    entries["meta.hum_line_hz"] = {"source": src_hz, "output": out_hz}
    entries["meta.hum_line_coarse"] = {"source": src_coarse, "output": out_coarse}
    return entries
