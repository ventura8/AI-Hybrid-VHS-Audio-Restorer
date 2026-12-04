"""Synthetic programme and tone signals shared by the hum-line tests."""

import numpy as np

RATE = 8000


def programme(seconds, line_hz=None, line_db=-30.0, seed=0):
    """Bursts of loud noise (the loud frames) over a quiet bed, with an optional steady hum `line_db` dBFS peak at
    `line_hz` and its second harmonic 20 dB under it (a family needs two held harmonics)."""
    rng = np.random.default_rng(seed)
    count = seconds * RATE
    t = np.arange(count) / RATE
    gate = (np.floor(t / 2.0) % 2 == 0).astype(float)
    signal = 0.3 * rng.standard_normal(count) * gate + 1e-4 * rng.standard_normal(count)
    if line_hz:
        signal = signal + 10.0 ** (line_db / 20.0) * (np.sin(2 * np.pi * line_hz * t) + 0.1 * np.sin(4 * np.pi * line_hz * t))
    return signal


def tone(seconds, freq, level_db):
    """A steady sine `level_db` dBFS peak."""
    return 10.0 ** (level_db / 20.0) * np.sin(2 * np.pi * freq * np.arange(seconds * RATE) / RATE)
