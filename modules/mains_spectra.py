"""The mains votes' quiet-frame spectra, taken a block of frames at a time.

`spectral_denoise.frame_powers` holds every frame of the file at once (bins x frames, complex then
power): a 2 h tape at 48 kHz is about 42,000 frames of 8,193 bins, 5.5 GB complex and 2.8 GB power,
and the measured centre's 4 s windows (`MEASURED_FINE_WINDOW_S`) another 2.7 GB of windowed samples and
2.7 GB of spectrum. Here each spectrum is computed a block of `BLOCK_FRAMES` frames at a time, twice: once
for every frame's level, once more for the quietest 30% the readings keep. The frames, their window and
their scaling are the ones the whole-file call takes (the STFT block is `scipy.signal.stft` itself on the
same zero-padded samples), so the readings stay those of the whole-file arrays up to summation order;
the peak is one block, a few hundred MB at 48 kHz, whatever the tape's length.
"""

import numpy as np
import scipy.signal

from . import spectral_denoise

# Frames per block: 64 STFT frames of 16384 samples (8193 bins) or 64 4 s windows at 48 kHz (96001 bins).
BLOCK_FRAMES = 64


def _zero_padded(signal_data, low, high):
    """`signal_data[low:high]`, the samples outside the signal read as zeros."""
    segment = np.zeros(high - low, dtype=np.result_type(np.asarray(signal_data[:0]).dtype, np.float32))
    start, stop = max(low, 0), min(high, len(signal_data))
    if stop > start:
        offset = start - low
        segment[offset:][: stop - start] = signal_data[start:stop]
    return segment


def stft_frame_count(length):
    """The frames `scipy.signal.stft` (zero boundary, padded) cuts from `length` samples at the mains detector's size."""
    hop = spectral_denoise.MAINS_DETECT_MIN_SAMPLES // 2
    return (length + (-length) % hop) // hop + 1


def stft_block(signal_data, sample_rate, first, last):
    """Frames `first`..`last` - 1 of `frame_powers`' STFT, power per frame (frames x bins)."""
    size = spectral_denoise.MAINS_DETECT_MIN_SAMPLES
    hop = size // 2
    segment = _zero_padded(signal_data, first * hop - hop, (last - 1) * hop + hop)
    _freqs, _times, spectrum = scipy.signal.stft(segment, sample_rate, nperseg=size, boundary=None, padded=False, scaling="psd")
    return (np.abs(spectrum) ** 2).T


def stft_freqs(sample_rate):
    """The STFT's bin frequencies."""
    return np.fft.rfftfreq(spectral_denoise.MAINS_DETECT_MIN_SAMPLES, 1.0 / sample_rate)


def window_block(signal_data, size, first, last):
    """Non-overlapping Hann windows `first`..`last` - 1 of `size` samples, power per window (windows x bins)."""
    start, stop = first * size, last * size
    frames = np.asarray(signal_data[start:stop]).reshape(last - first, size) * np.hanning(size)
    return np.abs(np.fft.rfft(frames, axis=1)) ** 2


def _levels(block, count):
    """Each frame's level (its power summed over the bins), a block at a time."""
    return np.concatenate([block(first, min(first + BLOCK_FRAMES, count)).sum(axis=1) for first in range(0, count, BLOCK_FRAMES)])


def _quiet_blocks(block, count):
    """Yield each block's quietest-30% frames (frames x bins), the share taken over the whole file's levels."""
    levels = _levels(block, count)
    quiet = levels <= np.quantile(levels, spectral_denoise.QUIET_FRACTION)
    for first in range(0, count, BLOCK_FRAMES):
        last = min(first + BLOCK_FRAMES, count)
        if quiet[first:last].any():
            yield block(first, last)[quiet[first:last]]


def quiet_frames(block, count):
    """The quietest 30% of `count` frames' power, bins x frames (bins x 0 when NaN levels leave no frame quiet)."""
    rows = list(_quiet_blocks(block, count))
    return np.concatenate(rows, axis=0).T if rows else np.empty((_bins(block, count), 0))


def _bins(block, count):
    """The number of bins in one of `block`'s frames."""
    return block(0, min(1, count)).shape[1]


def quiet_mean(block, count):
    """The quietest 30% of `count` frames' mean power per bin, never holding more than a block."""
    total, frames = 0.0, 0
    for rows in _quiet_blocks(block, count):
        total = total + rows.sum(axis=0)
        frames += len(rows)
    return total / frames if frames else np.full(_bins(block, count), np.nan)
