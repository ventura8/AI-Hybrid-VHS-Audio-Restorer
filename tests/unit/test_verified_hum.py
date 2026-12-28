"""Verified hum repair: f0 track, least-squares harmonics, audible lines, ramped estimate."""

import numpy as np

from modules import verified_hum

RATE = 8000
SECONDS = 4.0


def _hum(amp=0.08, f0=50.0):
    time = np.arange(int(SECONDS * RATE)) / RATE
    tone = amp * np.sin(2.0 * np.pi * f0 * time) + 0.04 * np.sin(2.0 * np.pi * 3.0 * f0 * time)
    hiss = 0.01 * np.sin(2.0 * np.pi * 220.0 * time)
    mono = (tone + hiss).astype(np.float32)
    return np.column_stack([mono, mono])


def _event(start=0, end=None):
    stop = int(SECONDS * RATE) if end is None else end
    return {"type": "hum", "start": start, "end": stop, "channel": None, "severity": 20.0, "meta": {"mains_hz": 50.0}}


def test_plan_finds_the_injected_50_hz_series():
    audio = _hum()
    planned = verified_hum.plan_audible(audio[:, 0], RATE, 50.0)
    assert planned is not None
    f0, harmonics = planned
    assert abs(f0 - 50.0) < 1.0
    assert 1.0 in set(harmonics)
    assert 3.0 in set(harmonics)


def test_repair_lowers_the_injected_hum_and_ramps_the_edges():
    audio = _hum()
    repaired = verified_hum.repair_span(audio, _event(), RATE)
    assert repaired is not audio
    assert float(np.sqrt(np.mean(repaired**2))) < float(np.sqrt(np.mean(audio**2)))
    edge = repaired[0, 0] - audio[0, 0]
    mid = repaired[len(repaired) // 2, 0] - audio[len(repaired) // 2, 0]
    assert abs(edge) < abs(mid)


def test_a_span_shorter_than_one_fit_frame_is_left_alone():
    audio = _hum()
    short = int(0.05 * RATE)
    assert verified_hum.repair_span(audio, _event(0, short), RATE) is audio


def test_a_quiet_span_with_no_audible_series_returns_none():
    time = np.arange(int(SECONDS * RATE)) / RATE
    quiet = (0.01 * np.sin(2.0 * np.pi * 220.0 * time)).astype(np.float64)
    assert verified_hum.estimate_channel(quiet, RATE, 50.0) is None
