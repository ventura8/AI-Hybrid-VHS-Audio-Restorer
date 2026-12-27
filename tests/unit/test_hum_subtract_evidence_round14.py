"""Hum evidence, review round 14 (modules/hum_subtract.py).

Weak hum (10 dB over the noise) with only odd harmonics under speech: its third harmonic stood 8.9 dB over the
block's median in one block, under `BLOCK_LINE_DB`, so that block showed no hum and the span was refused. The low
harmonics that support a fundamental now stand at `BLOCK_SUPPORT_DB`. A zero quiet floor let every candidate stand,
and an even count of block fundamentals anchored on their midpoint, which no block supports.
"""

import numpy as np

from modules import hum_subtract

RATE = 16000


def _clock(seconds):
    return np.arange(int(seconds * RATE)) / RATE


def _speech(clock, rng):
    envelope = (np.sin(2 * np.pi * 0.3 * clock) > 0) * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * clock)) ** 2
    tones = sum(np.sin(2 * np.pi * f * clock + rng.uniform(0, 6)) for f in (130, 260, 390, 520, 650, 780, 1500, 2500))
    return 0.05 * envelope * tones / 8 + 0.02 * envelope * rng.standard_normal(len(clock))


def _weak_odd_hum_under_speech():
    clock = _clock(120.0)
    rng = np.random.default_rng(3)
    for draw in range(2):
        rng.standard_normal(len(clock))
    _speech(clock, rng)
    for draw in range(2):
        rng.standard_normal(len(clock))
    amplitude = 0.003 * np.sqrt(2 / RATE) * 10**0.5 * np.sqrt(1.5)
    hum = sum(amplitude / np.sqrt(k) * np.sin(2 * np.pi * 50.0 * k * clock) for k in (1, 3))
    noise = 0.003 * rng.standard_normal(len(clock))
    return hum + noise + _speech(clock, rng)


def test_weak_odd_only_hum_under_speech_is_accepted():
    assert hum_subtract.persists(_weak_odd_hum_under_speech(), RATE, 50.0)


def test_a_zero_quiet_floor_lets_no_candidate_stand():
    clock = _clock(30.0)
    rng = np.random.default_rng(1)
    note = 0.02 * np.exp(-clock / 6.0) * (np.sin(2 * np.pi * 52.0 * clock) + 0.5 * np.sin(2 * np.pi * 104.0 * clock))
    block = (clock >= 12.0) * (0.003 * rng.standard_normal(len(clock)) + note)
    candidates, total = hum_subtract.block_table(block, RATE, 50.0)
    assert np.isfinite(total).sum() < 0.05 * len(candidates)


def test_consensus_of_an_even_count_takes_a_block_fundamental():
    candidates = np.array([50.0, 50.5])
    tables = [(candidates, np.array([1.0, -np.inf])), (candidates, np.array([-np.inf, 1.0]))]
    choice = hum_subtract.consensus_f0(tables, 50.0)
    assert choice == (50.0, 50.0)
    assert hum_subtract.pick_f0(tables[0], choice, hum_subtract.BLOCK_DRIFT_HZ) == (50.0, 50.0)


def test_pickling_copies_the_cache_under_the_guard():
    evidence = hum_subtract.TapeEvidence("unused.wav", [], "head")
    evidence.cache[(0, 1, 2)] = {0: (50.0, 1.0)}
    guard = evidence.lock

    class Watch:
        held = []

        def __enter__(self):
            Watch.held.append(True)
            return guard.__enter__()

        def __exit__(self, *exc):
            return guard.__exit__(*exc)

    evidence.lock = Watch()
    state = evidence.__getstate__()
    assert Watch.held == [True]
    assert state["cache"] == evidence.cache
    assert state["cache"] is not evidence.cache
