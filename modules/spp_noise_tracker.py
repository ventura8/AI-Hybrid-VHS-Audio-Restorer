"""Speech-presence-probability noise tracking (Gerkmann and Hendriks, 2012).

"Unbiased MMSE-Based Noise Power Estimation With Low Complexity and Low Tracking Delay"
(IEEE TASLP 20(4)): per bin, the a posteriori probability that speech is present is read from
the periodogram against the previous noise estimate under a fixed a priori SNR, and the noise
power is updated by its conditional expectation:

- P(H1 | y) = 1 / (1 + (P0 / P1) (1 + xi) exp(-|y|^2 / sigma^2 * xi / (1 + xi))), P1 = P0 = 0.5,
  xi = 15 dB;
- a bin whose probability, smoothed by 0.9, stands over 0.99 has its probability capped at 0.99,
  so the estimate cannot stagnate under a step that the probability reads as speech for good;
- E[|N|^2 | y] = (1 - P) |y|^2 + P sigma^2, and sigma^2 <- 0.8 sigma^2 + 0.2 E[|N|^2 | y].

Frames are 32 ms with a 50 % hop under the square root of a periodic Hann window. The recursion
runs frame by frame, vectorised over the bins (and over the channels' mean power).

The tracker follows a step in the noise within about half a second (the probability reads a
noise step of under 15 dB as noise) and holds under speech, whose harmonics stand well over
xi above the noise.
"""

import numpy as np
import scipy.signal

FRAME_S = 0.032
PRIOR_H1 = 0.5
XI_H1_DB = 15.0
ALPHA = 0.8
SPP_SMOOTH = 0.9
SPP_CAP = 0.99
EPS = 1e-20


def frame_length(rate):
    """The tracker's frame in samples at `rate`: 32 ms, rounded to an even count."""
    return max(16, 2 * int(round(FRAME_S * rate / 2.0)))


def window(length):
    """The square root of a periodic Hann window: its square overlap-adds to one at half a frame."""
    return np.sqrt(scipy.signal.get_window("hann", length, fftbins=True))


def periodogram(samples, rate):
    """`(frames x bins)` power of `samples` (mono, or `(n, channels)` read as the channels' mean power) on the
    tracker's grid, and the bins' frequencies."""
    data = np.asarray(samples, dtype=np.float64)
    data = data[:, None] if data.ndim == 1 else data
    length = frame_length(rate)
    hop = length // 2
    if len(data) < length:
        return np.zeros((0, length // 2 + 1)), np.fft.rfftfreq(length, 1.0 / rate)
    frames = np.lib.stride_tricks.sliding_window_view(data, length, axis=0)[::hop]
    power = np.mean(np.abs(np.fft.rfft(frames * window(length), axis=-1)) ** 2, axis=1)
    return power, np.fft.rfftfreq(length, 1.0 / rate)


def hop_seconds(rate):
    """The tracker's hop in seconds at `rate`."""
    return (frame_length(rate) // 2) / float(rate)


class SppNoiseTracker:
    """The recursion's state: the noise power per bin and the smoothed speech presence probability."""

    def __init__(self, initial_noise):
        self.noise = np.maximum(np.asarray(initial_noise, dtype=np.float64), EPS)
        self.smoothed = np.zeros_like(self.noise)
        xi = 10.0 ** (XI_H1_DB / 10.0)
        self.odds = (1.0 - PRIOR_H1) / PRIOR_H1 * (1.0 + xi)
        self.exponent = xi / (1.0 + xi)

    def presence(self, power):
        """The capped speech presence probability of one frame's power, advancing the smoothed probability."""
        ratio = np.minimum(power / self.noise * self.exponent, 700.0)
        probability = 1.0 / (1.0 + self.odds * np.exp(-ratio))
        self.smoothed = SPP_SMOOTH * self.smoothed + (1.0 - SPP_SMOOTH) * probability
        return np.where(self.smoothed > SPP_CAP, np.minimum(probability, SPP_CAP), probability)

    def update(self, power):
        """Feeds one frame's power per bin; returns the noise estimate after it."""
        probability = self.presence(power)
        expected = (1.0 - probability) * power + probability * self.noise
        self.noise = ALPHA * self.noise + (1.0 - ALPHA) * expected
        return self.noise

    def track(self, powers):
        """The noise estimate after each frame of `powers` (frames x bins)."""
        out = np.empty((len(powers), len(self.noise)))
        for index, power in enumerate(powers):
            out[index] = self.update(power)
        return out


def initial_from(powers, frames=5):
    """A starting estimate when none is known: the mean of the first `frames` frames' power."""
    return np.mean(np.asarray(powers)[: max(1, frames)], axis=0)


def track(samples, rate, initial_noise=None):
    """`(noise per frame and bin, bin frequencies)` of `samples` tracked from `initial_noise` (on the tracker's
    bins; the first frames' mean power when None)."""
    powers, freqs = periodogram(samples, rate)
    if not len(powers):
        return np.zeros((0, len(freqs))), freqs
    start = initial_from(powers) if initial_noise is None else initial_noise
    return SppNoiseTracker(start).track(powers), freqs
