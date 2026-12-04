"""ISO 226:2003's threshold in quiet and the 2 s Hann stretch spectra both mains-line readings share.

The scan's audible mains vote (`modules.mains_audible`) and the ear's hum reading (`modules.ear.hum_line`) read a
line the same way: the signal at `READ_RATE` in 2 s Hann stretches every 1 s (0.5 Hz bins), played so that its loud
frames sit at ear v4's critical level, against ISO 226 at the line's own frequency. Levels and spectra are computed
`BLOCK_STRETCHES` stretches at a time, row by row the same numbers as over the whole array, so a 3-4 h side never
materialises every spectrum.
"""

import numpy as np
import scipy.signal

from modules.ear import auditory, hiss_floor

# ISO 226:2003 threshold in quiet (dB SPL), interpolated on log frequency, clamped at 20-250 Hz.
ISO_226_HZ = (20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0)
ISO_226_DB = (78.5, 68.7, 59.5, 51.1, 44.0, 37.5, 31.5, 26.5, 22.1, 17.9, 14.4, 11.4)
# The reading: 2 s stretches every 1 s at 2 kHz (0.5 Hz bins); the quietest QUIET_FRACTION of them.
READ_RATE = 2000
STRETCH = 2 * READ_RATE
HOP = READ_RATE
QUIET_FRACTION = 0.3
# Stretches per block while levels and spectra are computed.
BLOCK_STRETCHES = 512


def iso226_threshold_db(freq_hz):
    """ISO 226:2003's threshold in quiet at `freq_hz` (dB SPL), log-frequency interpolation, clamped at 20-250 Hz."""
    return float(np.interp(np.log(freq_hz), np.log(ISO_226_HZ), ISO_226_DB))


def spl_offset_db(signal_data):
    """dB to add to a mean-square dBFS so the signal's loud frames play at ear v4's critical level."""
    loud = auditory.loud_frame_power(np.asarray(signal_data, dtype=np.float64)[:, np.newaxis])
    return float(hiss_floor.L_CRIT_DB - 10.0 * np.log10(loud))


def stretch_freqs():
    """The stretch spectra's bin frequencies."""
    return np.fft.rfftfreq(STRETCH, 1.0 / READ_RATE)


def stretches(signal_data, sample_rate):
    """The signal at `READ_RATE` as a (stretches x `STRETCH`) view, one row every `HOP`; None under one stretch."""
    low = scipy.signal.resample_poly(np.asarray(signal_data, dtype=np.float64), READ_RATE, int(sample_rate))
    if len(low) < STRETCH:
        return None
    return np.lib.stride_tricks.sliding_window_view(low, STRETCH)[::HOP]


def _blocks(count):
    """Slices of `BLOCK_STRETCHES` over `count` rows."""
    return [slice(start, start + BLOCK_STRETCHES) for start in range(0, count, BLOCK_STRETCHES)]


def stretch_levels(rows):
    """Each stretch's mean square, block by block."""
    return np.concatenate([np.mean(rows[block] ** 2, axis=1) for block in _blocks(len(rows))])


def stretch_power(rows, selected):
    """The mean-square scaled Hann power spectra of the stretches `selected` (indices into `rows`), block by block."""
    window = np.hanning(STRETCH)
    scale = 2.0 / (STRETCH * np.sum(window**2))
    parts = [scale * np.abs(np.fft.rfft(rows[selected[block]] * window, axis=1)) ** 2 for block in _blocks(len(selected))]
    return np.concatenate(parts) if parts else np.zeros((0, STRETCH // 2 + 1))
