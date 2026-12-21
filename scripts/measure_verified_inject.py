"""Synthetic defects for `scripts/measure_verified_repair.py`.

Clicks, crackle, dropouts, clipping and hum are painted onto a clean excerpt
from barely audible to heavy. The measuring script scores the repair against
the clean reference.
"""

import numpy as np
import soundfile as sf

EXCERPT_S = 15.0
RATE_FALLBACK = 44100
DROPOUT_MS = (2, 10, 40, 80, 200)
CLICK_AMPS = (0.18, 0.35, 0.55, 0.75)
CRACKLE_AMPS = (0.15, 0.28, 0.42)
HUM_AMPS = (0.05, 0.10)
BENCH_S = 300.0
BENCH_EVENTS = 300


def excerpt(path):
    """The first `EXCERPT_S` of a clean reference, stereo float32."""
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    frames = min(len(audio), int(round(EXCERPT_S * rate)))
    return np.array(audio[:frames], dtype=np.float32, copy=True), int(rate or RATE_FALLBACK)


def inject(clean, rate, kind):
    """`(damaged, events)` of `kind` on a copy of `clean`."""
    damaged = np.array(clean, copy=True)
    injectors = {
        "click": inject_clicks,
        "crackle": inject_crackle,
        "dropout": inject_dropouts,
        "clip": inject_clip,
        "hum": inject_hum,
    }
    return damaged, injectors[kind](damaged, rate)


def inject_clicks(audio, _rate):
    """Four clicks from barely audible to heavy."""
    events = []
    shape = np.array([1.0, -0.64, 0.36, -0.17, 0.07], dtype=np.float32)
    for at, amp in zip(_centres(len(audio), 4), CLICK_AMPS):
        stop = at + 5
        audio[at:stop] += (amp * shape)[:, None]
        events.append(event("click", at, stop, 30.0, {"amp": amp}))
    return events


def inject_crackle(audio, rate):
    """Three 0.25 s crackle spans from light to heavy."""
    events = []
    width = int(0.25 * rate)
    for index, amp in enumerate(CRACKLE_AMPS):
        start = int((index + 1) * len(audio) / (len(CRACKLE_AMPS) + 1))
        stop = min(len(audio), start + width)
        _paint_crackle(audio, start, stop, rate, amp)
        events.append(event("crackle", start, stop, 8.0, {"amp": amp}))
    return events


def _paint_crackle(audio, start, stop, rate, amp):
    """Impulses of `amp` inside `[start, stop)`."""
    shape = np.array([1.0, -0.55, 0.2], dtype=np.float32)
    for at in range(start + 20, stop - 20, max(8, rate // 80)):
        audio[slice(at, at + 3)] += (amp * shape)[:, None]


def inject_dropouts(audio, rate):
    """Dropouts of 2, 10, 40, 80 and 200 ms."""
    events = []
    for index, ms in enumerate(DROPOUT_MS):
        width = max(1, int(round(ms * rate / 1000.0)))
        start = int((index + 1) * len(audio) / (len(DROPOUT_MS) + 1))
        stop = min(len(audio), start + width)
        loud = float(np.sqrt(np.mean(audio[start:stop] ** 2)))
        audio[start:stop] = 0.0
        events.append(event("dropout", start, stop, 40.0, {"ms": ms, "loudness": loud}))
    return events


def inject_clip(audio, _rate):
    """Clip at a ceiling the ear's plateau rule can see, and map every remaining plateau."""
    peak = float(np.max(np.abs(audio)))
    ceiling = _clip_ceiling(peak)
    audio[:] = np.clip(audio, -ceiling, ceiling)
    return [
        {**event("clip", start, stop, 3.0), "channel": index}
        for index, channel in enumerate(audio.T)
        for start, stop in _plateaus(channel, ceiling)
    ]


def _clip_ceiling(peak):
    """A clip level at or above `CLIP_MIN_PEAK` (0.5), near 60 % of the excerpt peak."""
    if peak > 0.60:
        return 0.60
    return max(0.51, 0.85 * max(peak, 1e-6))


def _plateaus(channel, ceiling):
    """Every run of at least three samples within 0.2 % of `ceiling`."""
    mask = np.abs(channel) >= 0.998 * ceiling
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    runs = zip(edges[0::2], edges[1::2])
    return [(int(start), int(stop)) for start, stop in runs if stop - start >= 3]


def inject_hum(audio, rate):
    """Two hum spans, light then heavy, with clean margins for the sample identity check."""
    events = []
    mid = len(audio) // 2
    margin = rate // 2
    if mid - margin < 2 * rate:
        raise ValueError("Hum measurements require two 2 s spans and two 0.5 s margins")
    spans = ((margin, mid), (mid, len(audio) - margin))
    for (start, stop), amp in zip(spans, HUM_AMPS):
        time = np.arange(stop - start) / float(rate)
        hum = amp * np.sin(2 * np.pi * 50.0 * time) + 0.5 * amp * np.sin(2 * np.pi * 150.0 * time)
        audio[start:stop] += hum.astype(np.float32)[:, None]
        events.append(event("hum", start, stop, 20.0, {"mains_hz": 50.0, "amp": amp}))
    return events


def _centres(length, count):
    """`count` sample indices spread through `length`."""
    return [int((index + 1) * length / (count + 1)) for index in range(count)]


def event(kind, start, end, severity, meta=None):
    """One map event."""
    return {"type": kind, "start": int(start), "end": int(end), "channel": None, "severity": severity, "meta": meta or {}}


def bench_tape():
    """A 5 min stereo programme with 300 injected clicks."""
    rate = RATE_FALLBACK
    frames = int(BENCH_S * rate)
    time_axis = np.arange(frames) / float(rate)
    mono = 0.2 * np.sin(2.0 * np.pi * 220.0 * time_axis) + 0.02 * np.sin(2.0 * np.pi * 880.0 * time_axis)
    audio = np.column_stack([mono, mono]).astype(np.float32)
    events = []
    shape = np.array([0.7, -0.45, 0.25, -0.12, 0.05], dtype=np.float32)
    for index in range(BENCH_EVENTS):
        at = int((index + 1) * frames / (BENCH_EVENTS + 1))
        audio[slice(at, at + 5)] += shape[:, None]
        events.append(event("click", at, at + 5, 30.0))
    return audio, rate, {"version": 2, "sample_rate": rate, "events": events}
