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
the median of the votes agreeing (+-0.5 %, at least 0.25 Hz) with the most-voted one (the nominal without a vote).
Harmonics 1-4 are then read at k * f0' (+-0.5 %, at least 0.5 Hz) over the quietest 30 % of stretches: the median
power of the stretches holding the line, weighted by their share s, in full from s = 0.5 and ramped linearly to none
at s = 0.25. The margin is that level in dB SPL less ISO 226 at the line's frequency, never under -30 dB; the file's
margin is the most audible line's. Until 2026-12-04 the median ran over every stretch with the unheld ones at -200 dB
and f0' needed h1 or h2 held in half the stretches: a noise redraw that moved one stretch across that switch moved the
margin 100 dB or more (v151_v2_confirm/HUM_LINE_JITTER.md, HUM_LINE_CONTINUOUS.md).

Pending the ear's confirmation (AGENTS.md section 3): scored and stored on every card, read by no grid, guard or loop.
"""

from dataclasses import dataclass

import numpy as np
import scipy.signal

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
# A side at or under this RMS (dBFS) reads no line (digital silence).
MIN_LEVEL_DBFS = -90.0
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


def quiet_spectra(mono, rate):
    """The quietest `QUIET_FRACTION` of the 2 s stretches at `READ_RATE`; None when the side is too short."""
    low = scipy.signal.resample_poly(mono, READ_RATE, int(rate))
    if len(low) < STRETCH:
        return None
    window = np.hanning(STRETCH)
    stretches = np.lib.stride_tricks.sliding_window_view(low, STRETCH)[::HOP]
    power = 2.0 / (STRETCH * np.sum(window**2)) * np.abs(np.fft.rfft(stretches * window, axis=1)) ** 2
    level = np.mean(stretches**2, axis=1)
    quiet = level <= np.quantile(level, QUIET_FRACTION)
    return Spectra(np.fft.rfftfreq(STRETCH, 1.0 / READ_RATE), power[quiet])


def _held_candidates(spectra, nominal_hz):
    """The fundamental each quiet stretch holds, from h1 and from h2 halved, within +-`FIND_REL` of `nominal_hz`."""
    found = []
    for k in F0_HARMONICS:
        peaks, _, held = _held_peaks(spectra, k * nominal_hz, FIND_REL)
        found.append(spectra.freqs[peaks[held > 0]] / k)
    return np.concatenate(found)


def family_f0_hz(spectra, family_hz):
    """The family's measured fundamental: where h1 and h2 halved hold most often over the quiet stretches; else the nominal.

    Every stretch's held peak is a vote, so a redraw that drops a few votes moves no choice that a clear majority made.
    Every harmonic is read at k times it, so a programme partial within 5 % of h3 or h4 cannot pass for hum.
    """
    candidates = _held_candidates(spectra, family_hz)
    if not candidates.size:
        return family_hz
    tolerance = np.maximum(READ_REL * candidates, F0_VOTE_HZ)
    votes = np.sum(np.abs(candidates[:, np.newaxis] - candidates[np.newaxis, :]) <= tolerance[:, np.newaxis], axis=1)
    best = candidates[np.lexsort((np.abs(candidates - family_hz), -votes))[0]]
    return float(np.median(candidates[np.abs(candidates - best) <= max(READ_REL * best, F0_VOTE_HZ)]))


def _fundamentals(spectra):
    """(family, measured fundamental) for every mains family."""
    return [(family, family_f0_hz(spectra, family)) for family in FAMILIES_HZ]


def _line_power(row, freqs, peak):
    """(the line's power at bin `peak` of one stretch: its lobe less the ring's noise in as many bins; how fully it is held).

    Held (1) where the bin is a local peak whose lobe clears its ring by 3 dB, else 0. A soft hold (linear in dB from
    0 to 3 dB) was tried: noise peaks then hold a third of the stretches and a line-free bed read +7 dB.
    """
    offset = np.abs(freqs - freqs[peak])
    ring = (2 * LOBE_BINS + 1) * np.mean(row[(offset <= RING_HZ) & (offset > RING_GAP_HZ)])
    lobe = float(np.sum(row.take(np.arange(peak - LOBE_BINS, peak + LOBE_BINS + 1))))
    local_peak = row[peak] > 0 and row[peak] >= max(row[peak - 1], row[peak + 1])
    held = local_peak and lobe >= ring * 10.0 ** (LINE_MIN_OVER_RING_DB / 10.0)
    return lobe - ring, float(held)


def _held_peaks(spectra, line_hz, rel, min_hz=0.0):
    """Per quiet stretch: the strongest bin within +-max(`rel` * `line_hz`, `min_hz`), its line power and held flag."""
    near = np.flatnonzero(np.abs(spectra.freqs - line_hz) <= max(rel * line_hz, min_hz))
    peaks = near[np.argmax(spectra.power[:, near], axis=1)]
    read = np.array([_line_power(row, spectra.freqs, peak) for row, peak in zip(spectra.power, peaks)]).reshape(-1, 2)
    return peaks, read[:, 0], read[:, 1]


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


def line_margin_db(spectra, line_hz, offset_db):
    """(the line's steady level in dB SPL over ISO 226 at its frequency, at least `MARGIN_FLOOR_DB`; the frequency read)."""
    _, power, held = _held_peaks(spectra, line_hz, READ_REL, READ_MIN_HZ)
    margin = 10.0 * np.log10(max(steady_power(power, held), 0.0) + 1e-30) + offset_db - iso226_threshold_db(line_hz)
    return max(MARGIN_FLOOR_DB, float(margin)), line_hz


def _audible_level(mono):
    """True when the side is louder than `MIN_LEVEL_DBFS` (digital silence reads no line)."""
    rms = float(np.sqrt(np.mean(np.square(mono)))) if mono.size else 0.0
    return 20.0 * np.log10(rms + 1e-20) > MIN_LEVEL_DBFS


def side_lines(mono, rate):
    """{nominal Hz: (margin dB, measured Hz)} for every family harmonic; {} for a silent or too short side."""
    mono = np.asarray(mono, dtype=np.float64)
    spectra = quiet_spectra(mono, rate) if _audible_level(mono) else None
    if spectra is None:
        return {}
    offset = spl_offset_db(mono)
    return {family * k: line_margin_db(spectra, k * f0, offset) for family, f0 in _fundamentals(spectra) for k in HARMONICS}


def side_margin(lines):
    """(the most audible line's margin, its measured Hz); (None, None) without lines."""
    if not lines:
        return None, None
    margin, line_hz = max(lines.values())
    return margin, line_hz


def hum_entries(source, output, rate):
    """`card.file` entries `dsp.hum_line_margin_db` / `dsp.hum_line_excess_db` and the lines read, for one pair."""
    src_margin, src_hz = side_margin(side_lines(source, rate))
    out_margin, out_hz = side_margin(side_lines(output, rate))
    entries = {}
    for name, (src_value, out_value) in {
        "dsp.hum_line_margin_db": (src_margin, out_margin),
        "dsp.hum_line_excess_db": (hiss_floor.excess(src_margin), hiss_floor.excess(out_margin)),
    }.items():
        delta = None if src_value is None or out_value is None else out_value - src_value
        entries[name] = {"source": src_value, "output": out_value, "delta": delta}
    entries["meta.hum_line_hz"] = {"source": src_hz, "output": out_hz}
    return entries
