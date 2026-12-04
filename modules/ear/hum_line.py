"""Ear reading of audible mains hum: `dsp.hum_line_margin_db` and its one-sided `dsp.hum_line_excess_db`.

No other ear reading judges hum present in a file. The hiss family weighs a band by w(f) (5e-18 at 50 Hz) and reads its
summaries from 1 kHz, the gap readings drop tonal bins, and the NMR's bands start at 50 Hz with their first bin at
64.6 Hz (44.1 kHz) or 70.3 Hz (48 kHz), so a 50 Hz line falls in no band (v151_v2_confirm/EAR_LOWFREQ_BLINDSPOT.md).
At 50-240 Hz audibility is absolute: the programme's spread excitation sits 10-40 dB under the threshold in quiet in
the quiet stretches of every measured set (HUM_AUDIBILITY.md), so this reading leaves masking out and reads each
line against ISO 226:2003 at its own frequency, the lenient side of Terhardt's curve by about 4 dB.

Each side plays at ear v4's critical level (`hiss_floor.L_CRIT_DB`: its own loud frames at 75 dB SPL, or the
calibrated listener's 86.8). The file is read in 2 s Hann stretches every 1 s at 2 kHz (0.5 Hz bins). For each mains
family (50 and 60 Hz) the measured fundamental f0' is the median, over the quiet stretches holding a line, of the
strongest local peak within +-5 % of h1 (else of h2, halved); harmonics 1-4 are then read at k * f0'
(+-0.5 %, at least 0.5 Hz) in every quiet stretch: its +-3-bin lobe less 7 times the mean of its +-6 Hz ring (1.5 Hz
left out), held only where the lobe stands 3 dB over those ring bins. A stretch without a held line reads the floor,
so the median over the quietest 30 % of stretches reads a line only where it is steady across them. The margin is
that median's level in dB SPL less ISO 226 at the line's frequency; the file's margin is the most audible line's.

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
# A line is found only where at least this share of the quiet stretches hold one (noise holds a few by chance).
STEADY_SHARE = 0.5
# A side at or under this RMS (dBFS) reads no line (digital silence).
MIN_LEVEL_DBFS = -90.0
FLOOR_DB = -200.0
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


def _held_level(row, freqs, peak):
    """The line's level at bin `peak` of one stretch (mean square), or None where no line stands there."""
    offset = np.abs(freqs - freqs[peak])
    ring = (2 * LOBE_BINS + 1) * np.mean(row[(offset <= RING_HZ) & (offset > RING_GAP_HZ)])
    lobe = float(np.sum(row.take(np.arange(peak - LOBE_BINS, peak + LOBE_BINS + 1))))
    local_peak = row[peak] > 0 and row[peak] >= max(row[peak - 1], row[peak + 1])
    held = local_peak and lobe >= ring * 10.0 ** (LINE_MIN_OVER_RING_DB / 10.0)
    return lobe - ring if held else None


def _read(spectra, line_hz, rel, min_hz=0.0):
    """Per quiet stretch: (level in dBFS mean square, FLOOR_DB where none is held; the peak's frequency)."""
    near = np.flatnonzero(np.abs(spectra.freqs - line_hz) <= max(rel * line_hz, min_hz))
    peaks = near[np.argmax(spectra.power[:, near], axis=1)]
    held = [_held_level(row, spectra.freqs, peak) for row, peak in zip(spectra.power, peaks)]
    levels = np.array([FLOOR_DB if value is None else 10.0 * np.log10(value) for value in held])
    return levels, spectra.freqs[peaks]


def measured_line_hz(spectra, nominal_hz):
    """The line's frequency: the median peak within +-`FIND_REL` over the stretches holding one; None unless steady."""
    levels, freqs = _read(spectra, nominal_hz, FIND_REL)
    held = levels > FLOOR_DB
    return float(np.median(freqs[held])) if np.mean(held) >= STEADY_SHARE else None


def family_f0_hz(spectra, family_hz):
    """The family's measured fundamental: from h1, else from h2 halved, else the nominal.

    Every harmonic is read at k times it, so a programme partial within 5 % of h3 or h4 cannot pass for hum.
    """
    h1 = measured_line_hz(spectra, family_hz)
    if h1 is not None:
        return h1
    h2 = measured_line_hz(spectra, 2.0 * family_hz)
    return family_hz if h2 is None else h2 / 2.0


def _fundamentals(spectra):
    """(family, measured fundamental) for every mains family."""
    return [(family, family_f0_hz(spectra, family)) for family in FAMILIES_HZ]


def line_margin_db(spectra, line_hz, offset_db):
    """(median over the quiet stretches of the line's dB SPL over ISO 226 at its frequency, the frequency read)."""
    levels, freqs = _read(spectra, line_hz, READ_REL, READ_MIN_HZ)
    thresholds = np.array([iso226_threshold_db(freq) for freq in freqs])
    return float(np.median(levels + offset_db - thresholds)), line_hz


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
