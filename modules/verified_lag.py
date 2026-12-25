"""How far an engine moved each channel, so the unmask pass (`modules/verified_repair.py`) reads the events there.

cathar's own azimuth stage aligns the channels again by an amount it does not report, up to `cathar_azimuth_max_ms`.
Where the pre-conditioning delayed a channel by a misread skew, it moves the other one about as far. The move is one
constant per channel, read here from the engine's input and output: the peak of their cross-correlation, summed over
windows spread through the tape, on first differences so that bass cannot flatten the peak.
"""

import numpy as np
import soundfile as sf

from .azimuth_shift import AZIMUTH_SAMPLE_RATE

WINDOW = 1 << 16
WINDOWS = 24
MIN_LAG = 2  # One sample is within what the click evidence search tolerates, and within a stage's own phase.
MIN_MATCH = 0.5


def channel_lags(source_wav, output_wav, max_ms):
    """`(left, right)`: the samples (at 44.1 kHz) `output_wav`'s channels are late by; zeros unless clearly moved."""
    with sf.SoundFile(str(source_wav)) as source, sf.SoundFile(str(output_wav)) as output:
        if (source.channels, output.channels) != (2, 2) or source.samplerate != output.samplerate:
            return 0, 0
        reach = int(np.ceil(max_ms * source.samplerate / 1000.0))
        lags = [_lag(sums, reach) for sums in _spectra(source, output)]
        scale = AZIMUTH_SAMPLE_RATE / source.samplerate
    return tuple(int(round(lag * scale)) for lag in lags)


def _spectra(source, output):
    """Per channel, the cross spectrum of the two files and each one's energy, summed over the windows."""
    frames = min(source.frames, output.frames)
    sums = [[np.zeros(WINDOW + 1, dtype=complex), 0.0, 0.0] for _ in range(2)]
    for start in np.unique(np.linspace(0, max(0, frames - WINDOW), WINDOWS).astype(int)):
        pair = [_window(file, int(start), min(WINDOW, frames)) for file in (source, output)]
        for held, before, after in zip(sums, pair[0].T, pair[1].T):
            _add(held, before, after)
    return sums


def _add(held, before, after):
    held[0] += np.conj(np.fft.rfft(before, 2 * WINDOW)) * np.fft.rfft(after, 2 * WINDOW)
    held[1] += float(before @ before)
    held[2] += float(after @ after)


def _window(file, start, count):
    """The first differences of `count` frames from `start`."""
    file.seek(start)
    return np.diff(file.read(count, dtype="float64", always_2d=True), axis=0)


def _lag(sums, reach):
    """The lag of the correlation peak within `reach` samples; 0 for a small one or a poor match."""
    cross, before, after = sums
    scale = np.sqrt(before * after)
    if scale <= 0.0:
        return 0
    curve = np.fft.irfft(cross)
    curve = np.roll(curve, reach)[: 2 * reach + 1] / scale
    lag = int(np.argmax(curve)) - reach
    return lag if abs(lag) >= MIN_LAG and curve[lag + reach] >= MIN_MATCH else 0
