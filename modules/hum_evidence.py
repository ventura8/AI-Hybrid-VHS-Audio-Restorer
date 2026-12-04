"""The hum canceller's own evidence for a series it would otherwise refuse (`apl_hum_own_evidence`, off).

`hum_cancel` refuses two kinds of series that real hum tapes carry. "No line at the
fundamental": a series without its first harmonic is read as a voice or a note an octave
over the mains, unless the scanner notched the fundamental upstream, so the scan's 0.74 s
head vote, silent on 26 real hummy IA clips (`v151_v2_confirm/MISSED_HUM.md`), refuses the
canceller too. "The lines do not agree on a mains fundamental": the refinement reads one
long transform of the opening 2^20 samples, and a tape whose opening carries programme
there (or no hum yet) is refused whole.

On, the canceller decides on the recording alone:

- Agreement is read over `STRETCHES` evenly spaced stretches of the file, not the opening
  one. The fundamental is the median of the stretches' estimates when more than half of
  them (and at least two) place it within the refinement range; a chord moves from
  stretch to stretch, mains does not.
- The fundamental is searched within `SPEED_TOLERANCE` of the detected family on the
  quiet frames' harmonic comb: hum recorded on tape plays back at the deck's speed.
- A re-read series (with or without its fundamental) is hum when at least
  `MIN_UPPER_LINES` of harmonics 1-8 are gated on the series, and its lowest line is held: it stands a median
  `QUIET_LINE_MIN_DB` over its neighbourhood frame by frame across the quietest 30% of
  frames (a held chord's partials come and go there, steady hum is in every frame), and
  it sits on the series (within the canceller's own tolerance) in more than half the
  stretches (a note moves, the deck's hum does not).

Measured offline (v151_v2_confirm/HUM_CANCEL_OWN_EVIDENCE.md): 12 of the 26 real
missed-hum IA clips gain a cancel (10 of them 0.6-3.4 Hz off nominal), a median 0.68 dB of
quiet-frame harmonic excess removed; none of the 18 local tapes (all "no mains hum"); but
91 of realistic-v2's 355 hum-free fixtures newly cancelled (37 speech, 54 music). Not a
default candidate as it stands.

Off, `hum_cancel` keeps its bytes (`tests/unit/test_hum_cancel_own_evidence.py`).
"""

import numpy as np

from .spectral_denoise import MAINS_HARMONICS, QUIET_FRACTION, frame_powers

# How many evenly spaced stretches agreement and steadiness are read over.
STRETCHES = 4
# At least this many of harmonics 2-8 on the series when the fundamental is missing.
MIN_UPPER_LINES = 2
# The lowest line's median per-frame prominence over the quietest frames (dB). The scan's
# 'series' vote (fix/mains-series-vote) holds its notched line to the same 4.5: the 10 real
# missed-hum IA clips it hits read 5.05-25.07, realistic-v2's hum-free music a median 0.87.
QUIET_LINE_MIN_DB = 4.5
# Hum recorded on tape plays back at the deck's speed, not the mains': IA 239 at 52.12 Hz,
# 043 at 58.68, 184 at 63.39, 126/207/267 near 98 (MAINS_SERIES.md, "Line-frequency gate").
# The fundamental is searched within this fraction of the detected family, every
# `COMB_STEP_HZ`. A free 45-66 Hz search picked programme combs at the range's edges on 7 of
# the 26 missed-hum clips (65.3-65.6 Hz on 031, 063, 267; 50 Hz family read at 58.4 on 132).
SPEED_TOLERANCE = 0.065
COMB_STEP_HZ = 0.02
# The per-frame prominence's peak and neighbourhood, in bins of the frame transform.
_PEAK_HALF_WIDTH = 1
_FLOOR_NEAR, _FLOOR_FAR = 3, 33


def stretch_starts(length, stretch, count=STRETCHES):
    """Up to `count` evenly spaced starts of `stretch` samples inside `length`; [0] when only one fits."""
    room = length - stretch
    if room <= 0:
        return [0]
    return sorted({int(round(room * index / (count - 1))) for index in range(count)})


def agreeing_offset(offsets, limit):
    """The median of the offsets within `limit` when more than half of them (and two or more) are; else None."""
    agreeing = [offset for offset in offsets if offset is not None and abs(offset) <= limit]
    enough = len(agreeing) >= max(2, len(offsets) // 2 + 1)
    return float(np.median(agreeing)) if enough else None


def quiet_frame_prominence_db(mono_signal, sample_rate, line_hz):
    """The median over the quietest 30% of frames of `line_hz`'s per-frame excess over its neighbourhood (dB)."""
    freqs, power, level = frame_powers(mono_signal, sample_rate)
    if power is None:
        return 0.0
    quiet = power[:, level <= np.quantile(level, QUIET_FRACTION)]
    index = int(np.argmin(np.abs(freqs - line_hz)))
    peak_rows = np.arange(max(index - _PEAK_HALF_WIDTH, 0), index + _PEAK_HALF_WIDTH + 1)
    below = np.arange(max(index - _FLOOR_FAR, 0), max(index - _FLOOR_NEAR + 1, 0))
    floor_rows = np.r_[below, np.arange(index + _FLOOR_NEAR, index + _FLOOR_FAR)]
    floor_rows = floor_rows[floor_rows < len(freqs)]
    peak = quiet.take(peak_rows, axis=0).max(axis=0) + 1e-20
    floor = np.median(quiet.take(floor_rows, axis=0), axis=0) + 1e-20
    return float(np.median(10.0 * np.log10(peak / floor)))


def comb_f0(freqs, psd, nominal_hz, harmonics=MAINS_HARMONICS):
    """The fundamental within `SPEED_TOLERANCE` of `nominal_hz` whose harmonics 1-8 stand highest over their neighbourhoods."""
    log_psd = np.log10(psd + 1e-30)
    bin_hz = freqs[1] - freqs[0]
    low, high = nominal_hz * (1.0 - SPEED_TOLERANCE), nominal_hz * (1.0 + SPEED_TOLERANCE)
    candidates = np.arange(low, high + COMB_STEP_HZ / 2, COMB_STEP_HZ)
    numbers = np.arange(1, harmonics + 1)
    centres = np.rint(np.outer(candidates, numbers) / bin_hz).astype(int)
    peak = np.max([log_psd[centres + shift] for shift in (-1, 0, 1)], axis=0)
    floor = np.median([log_psd[centres + shift] for shift in (-8, -6, -4, 4, 6, 8)], axis=0)
    return float(candidates[int(np.argmax((peak - floor).sum(axis=1)))])


def series_lines(gated):
    """The gated harmonics of the mains series proper (1-8), lowest first, as (harmonic, line frequency)."""
    return sorted((harmonic, line) for harmonic, line, _floor in gated if harmonic <= MAINS_HARMONICS)


def held_series(mono_signal, sample_rate, gated, on_series_share):
    """Whether a re-read series is held hum: two lines of h1-h8, the lowest steady in quiet and across stretches.

    `on_series_share(harmonic)` is the share of the stretches in which that harmonic sits on
    the series; the caller reads it with the canceller's own transform and tolerance.
    """
    lines = series_lines(gated)
    if len(lines) < MIN_UPPER_LINES:
        return False
    harmonic, line = lines[0]
    if quiet_frame_prominence_db(mono_signal, sample_rate, line) < QUIET_LINE_MIN_DB:
        return False
    return on_series_share(harmonic) > 0.5
