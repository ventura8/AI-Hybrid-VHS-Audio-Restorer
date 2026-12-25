"""Synthetic audio and maps for the planned two-pass tests."""

import json

import numpy as np

RATE = 44100


def voiced(seconds, rate=RATE, channels=2):
    """Harmonic voiced tone with a light floor, `(frames, channels)` float32."""
    time = np.arange(int(seconds * rate)) / rate
    voice = sum(np.sin(2 * np.pi * 140 * k * time + k) / k for k in range(1, 12))
    noise = np.random.default_rng(5).standard_normal(len(time)) * 0.0005
    return np.repeat((0.08 * voice + noise)[:, None], channels, axis=1).astype(np.float32)


def speech_hf(seconds, rate=RATE):
    """Harmonic speech with 3 s live phrases and 2 s pauses, carrying energy through 5.2 kHz."""
    time = np.arange(int(seconds * rate)) / rate
    low = sum(np.sin(2 * np.pi * 150 * k * time) / k for k in range(1, 12))
    high = sum(np.sin(2 * np.pi * hz * time) for hz in (3200.0, 3800.0, 4400.0, 5200.0))
    envelope = (0.6 + 0.4 * np.sin(2 * np.pi * 3 * time)) * (time % 5 < 3)
    return (0.08 * low + 0.025 * high) * envelope


def dropout(start, end, channel=None):
    return {"type": "dropout", "start": start, "end": end, "channel": channel, "severity": 40.0, "meta": {"floor_db": -30.0}}


def write_map(work_dir, events, rate=RATE):
    doc = {"version": 2, "sample_rate": rate, "events": events}
    (work_dir / "defect_map.json").write_text(json.dumps(doc), encoding="utf-8")


def band_db(audio, span, band, rate=RATE):
    power = np.abs(np.fft.rfft(audio[slice(*span), 0].astype(float))) ** 2
    freqs = np.fft.rfftfreq(span[1] - span[0], 1 / rate)
    return 10 * np.log10(power[(freqs > band[0]) & (freqs < band[1])].mean() + 1e-20)
