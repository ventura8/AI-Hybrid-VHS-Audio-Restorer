"""The scan's 'audible' mains vote (`scanner_mains_vote: audible`, opt-in): notch only a hum line the listener hears.

The other votes ask whether a mains line stands over its neighbourhood (the head's single bin, the whole signal's
harmonic excess). That reading is relative, and at 50-120 Hz audibility is absolute: a line 15-33 dB over its ring
can still sit 7-15 dB under the threshold of hearing (local tapes 007-016), while 29 of 38 IA noise fires the family
excess calls hum-free carry a line 1-20 dB over it (v151_v2_confirm/HUM_AUDIBILITY.md). So this vote plays the file
the way ear v4 does, its loud frames (`auditory.loud_frame_power`) at the critical level `ear.hiss_floor.L_CRIT_DB`
(75 dB SPL, or the calibrated listener's 86.8 with $AI_RESTORE_LISTENER), and reads each family harmonic's line in
2 s Hann stretches every 1 s (0.5 Hz bins at 2 kHz): the strongest bin within `LINE_SEARCH_REL` of the line, its
+-3-bin lobe less 7 times the mean of its +-6 Hz ring (1.5 Hz left out; the mean, as the median of a noise
spectrum sits 1.6 dB under its mean and read plain noise as a line), and only where that bin is a local peak (the
line itself sits within the search, not the skirt of a partial 2 Hz off: realistic-v2's 98 Hz music partial read as
100 Hz hum) and the lobe stands `LINE_MIN_OVER_RING_DB` over those 7 ring bins (a stretch without a line reads
none). It notches a harmonic only where that
line, as a median over the quietest `QUIET_FRACTION` of stretches, clears the ISO 226:2003 threshold in quiet at
the line's own frequency by `AUDIBLE_MARGIN_DB`.

It reads ISO 226, not the ear's masked threshold: the ear's NMR bands (`auditory.nmr_bands`) start at 50 Hz with
their first bin at 64.6 Hz (44.1 kHz) or 70.3 Hz (48 kHz), so the bin holding a 50 Hz line belongs to no band and
the line reaches `band_nmr` only by leakage. Masking by the programme rarely decides at these frequencies (the spread
excitation sits 10-40 dB under ISO 226 at 50 Hz in every measured set's quiet stretches), so it is left out.

The families are 50 and 60 Hz, fundamental (h1) and second harmonic (h2); the best margin's family wins, notched at
its fundamental when h1 clears (the pre-conditioning pair covers h2), else at its second harmonic. The head's vote
is ignored. With `mains_notch_center: measured` each line is read at k * f0' (`mains_vote.measured_centre_hz`), the
frequency a notch voted on that harmonic will sit on; the vote still returns the nominal line, as every other vote
does. A signal under one 2 s stretch (a short two-pass group) reads no line and keeps the head's vote.
"""

import math

import numpy as np
import scipy.signal

from modules.ear import auditory, hiss_floor

from . import mains_vote
from .config import MAINS_NOTCH_CENTER
from .filters import MAINS_CANDIDATES_BY_LINE_RATE
from .utils import log_msg

# A harmonic is notched when its quiet-stretch line clears ISO 226 by this many dB.
AUDIBLE_MARGIN_DB = 0.0
# ISO 226:2003 threshold in quiet (dB SPL), interpolated on log frequency.
ISO_226_HZ = (20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0)
ISO_226_DB = (78.5, 68.7, 59.5, 51.1, 44.0, 37.5, 31.5, 26.5, 22.1, 17.9, 14.4, 11.4)
FAMILIES_HZ = (50.0, 60.0)
HARMONICS = (1, 2)
# The reading: 2 s stretches every 1 s at 2 kHz (0.5 Hz bins).
READ_RATE = 2000
STRETCH = 2 * READ_RATE
HOP = READ_RATE
QUIET_FRACTION = 0.3
# The line: the strongest bin within this fraction (at least 0.5 Hz) of the harmonic.
LINE_SEARCH_REL = 0.005
LINE_SEARCH_MIN_HZ = 0.5
LOBE_BINS = 3
RING_HZ, RING_GAP_HZ = 6.0, 1.5
# A stretch holds a line only where its lobe stands this many dB over the same width of ring.
LINE_MIN_OVER_RING_DB = 3.0
# A file at or under this RMS (dBFS) gets no notch (digital silence).
MIN_LEVEL_DBFS = -90.0
FLOOR_DB = -200.0


def iso226_threshold_db(freq_hz):
    """ISO 226:2003's threshold in quiet at `freq_hz` (dB SPL), log-frequency interpolation, clamped at 20-250 Hz."""
    return float(np.interp(np.log(freq_hz), np.log(ISO_226_HZ), ISO_226_DB))


def spl_offset_db(signal_data):
    """dB to add to a mean-square dBFS so the file's loud frames play at ear v4's critical level."""
    loud = auditory.loud_frame_power(np.asarray(signal_data, dtype=np.float64)[:, np.newaxis])
    return float(hiss_floor.L_CRIT_DB - 10.0 * np.log10(loud))


def stretch_spectra(signal_data, sample_rate):
    """(freqs, power per stretch (stretches x bins, mean-square scaled), each stretch's RMS) at `READ_RATE`."""
    low = scipy.signal.resample_poly(np.asarray(signal_data, dtype=np.float64), READ_RATE, int(sample_rate))
    count = (len(low) - STRETCH) // HOP + 1
    freqs = np.fft.rfftfreq(STRETCH, 1.0 / READ_RATE)
    if count < 1:
        return freqs, np.zeros((0, len(freqs))), np.zeros(0)
    window = np.hanning(STRETCH)
    stretches = np.lib.stride_tricks.sliding_window_view(low, STRETCH)[::HOP][:count]
    power = 2.0 / (STRETCH * np.sum(window**2)) * np.abs(np.fft.rfft(stretches * window, axis=1)) ** 2
    return freqs, power, np.sqrt(np.mean(stretches**2, axis=1))


def _is_local_peak(spectrum, peak):
    """True when bin `peak` is a line's own peak (over zero, no lower than either neighbour), not another's skirt."""
    return spectrum[peak] > 0 and spectrum[peak] >= max(spectrum[peak - 1], spectrum[peak + 1])


def line_levels_db(freqs, power, line_hz):
    """(each stretch's line level in dBFS mean square, the line's frequency per stretch) near `line_hz`."""
    near = np.flatnonzero(np.abs(freqs - line_hz) <= max(LINE_SEARCH_REL * line_hz, LINE_SEARCH_MIN_HZ))
    peaks = near[np.argmax(power[:, near], axis=1)]
    levels = np.empty(len(peaks))
    for row, peak in enumerate(peaks):
        offset = np.abs(freqs - freqs[peak])
        ring = (2 * LOBE_BINS + 1) * np.mean(power[row, (offset <= RING_HZ) & (offset > RING_GAP_HZ)])
        lobe = np.sum(power[row].take(np.arange(peak - LOBE_BINS, peak + LOBE_BINS + 1)))
        held = _is_local_peak(power[row], peak) and lobe >= ring * 10.0 ** (LINE_MIN_OVER_RING_DB / 10.0)
        levels[row] = 10.0 * np.log10(lobe - ring) if held else FLOOR_DB
    return levels, freqs[peaks]


def quiet_margin_db(freqs, power, quiet, line_hz, offset_db):
    """The median over the quiet stretches of the line's level in dB SPL over ISO 226 at its own frequency."""
    levels, line_freqs = line_levels_db(freqs, power[quiet], line_hz)
    thresholds = np.array([iso226_threshold_db(freq) for freq in line_freqs])
    return float(np.median(levels + offset_db - thresholds))


def _line_hz(signal_data, sample_rate, family, harmonic, spectra=None):
    """Where harmonic `harmonic` of `family` is read: k * f0' with `mains_notch_center: measured`, else nominal.

    f0' is the centre a notch voted on that harmonic would get (`mains_vote.measured_centre_hz` of k * family), so a
    tape whose hum holds only an off-grid h2 (IA 126 at 98.36 Hz) is read where its h2 notch would sit.
    """
    nominal = harmonic * family
    if MAINS_NOTCH_CENTER != "measured":
        return nominal
    centre = mains_vote.measured_centre_hz(signal_data, sample_rate, nominal, spectra)
    return harmonic * centre if centre > 0 else nominal


def _readable(signal_data):
    """True when the file is louder than `MIN_LEVEL_DBFS` (digital silence reads no line)."""
    rms = float(np.sqrt(np.mean(np.square(signal_data, dtype=np.float64)))) if len(signal_data) else 0.0
    return 20.0 * np.log10(rms + 1e-20) > MIN_LEVEL_DBFS


def allowed_families(line_rate_hz=0.0):
    """The mains families the video line rate allows (`filters.MAINS_CANDIDATES_BY_LINE_RATE`): PAL 50, NTSC 60, both
    when the line rate names no standard."""
    candidates = MAINS_CANDIDATES_BY_LINE_RATE.get(line_rate_hz)
    return (candidates[0],) if candidates else FAMILIES_HZ


def family_margins(signal_data, sample_rate, line_rate_hz=0.0):
    """{(family, harmonic): quiet margin dB} for the families the line rate allows (50 / 60 Hz), h1 and h2; {} when
    the file is silent or too short."""
    if not _readable(signal_data):
        return {}
    freqs, power, level = stretch_spectra(signal_data, sample_rate)
    if level.size == 0:
        return {}
    quiet = level <= np.quantile(level, QUIET_FRACTION)
    offset = spl_offset_db(signal_data)
    spectra = mains_vote.MeasuredSpectra(signal_data, sample_rate)
    return {
        (family, harmonic): quiet_margin_db(freqs, power, quiet, _line_hz(signal_data, sample_rate, family, harmonic, spectra), offset)
        for family in allowed_families(line_rate_hz)
        for harmonic in HARMONICS
    }


def notch_from_margins(margins, margin_db=AUDIBLE_MARGIN_DB):
    """The notch the margins vote: the best audible line's family, at h1 when h1 clears, else at h2; 0.0 for none."""
    audible = {key: value for key, value in margins.items() if value >= margin_db}
    if not audible:
        return 0.0
    family = max(audible, key=audible.get)[0]
    return family if (family, 1) in audible else 2.0 * family


def too_short(signal_data, sample_rate):
    """True when the signal holds no whole `STRETCH` (2 s) at `READ_RATE`: no line can be read."""
    return math.ceil(len(signal_data) * READ_RATE / sample_rate) < STRETCH


def audible_notch(signal_data, sample_rate, head_notch, line_rate_hz=0.0):
    """'audible': the notch `notch_from_margins` reads from the whole analysed signal (logged), the head ignored.

    A signal under one 2 s stretch (a two-pass group that short) reads no line at all, so it keeps the head's vote
    rather than losing a notch nobody measured. A known line rate limits the vote to its own family (a PAL tape never
    votes 60 Hz).
    """
    if too_short(signal_data, sample_rate):
        return head_notch
    margins = family_margins(signal_data, sample_rate, line_rate_hz)
    notch = notch_from_margins(margins)
    if margins and notch != head_notch:
        readings = ", ".join(f"{family * harmonic:g} Hz {value:+.1f}" for (family, harmonic), value in margins.items())
        log_msg(
            f"    [Auto-Scan] Mains vote: audible reading notches {notch:g} Hz (the head's vote {head_notch:g} Hz; "
            f"quiet line over ISO 226: {readings} dB)."
        )
    return notch
