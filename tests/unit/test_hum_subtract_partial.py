"""Hum on part of a span only (modules/hum_subtract.py, review round 5).

30 s at 44.1 kHz, hum 0.01/0.006/0.004 at 50, 100 and 150 Hz under noise 0.001. Before the local caps, hum starting
at 15 s, stopping at 15 s or present from 9 s on read 0.0 dB: the span's quiet frames were hum-free, so every cap was
zero (and the 20th-percentile spectrum showed no line)."""

import time

import numpy as np
import pytest

from modules import hum_subtract

RATE = 44100
SECONDS = 30.0
EDGE_S = 3.0


def _time():
    return np.arange(int(SECONDS * RATE)) / RATE


def _hum():
    clock = _time()
    return sum(
        level * np.cos(2 * np.pi * 50.0 * k * clock + phase) for k, level, phase in ((1, 0.01, 0.3), (2, 0.006, 1.1), (3, 0.004, 2.0))
    )


def _noise():
    return 0.001 * np.random.default_rng(1).standard_normal(int(SECONDS * RATE))


def _evidence():
    """The tape's hum where it is unambiguous: the same series over a whole other span (review round 7)."""
    other = _hum() + 0.001 * np.random.default_rng(7).standard_normal(int(SECONDS * RATE))
    return [hum_subtract.tape_evidence(other, RATE, 50.0)]


def _rms(signal):
    return float(np.sqrt(np.mean(signal**2)))


@pytest.mark.parametrize("onset, offset", [(15.0, SECONDS), (0.0, 15.0), (9.0, SECONDS)])
def test_hum_on_part_of_the_span_comes_down_and_the_rest_is_left_alone(onset, offset):
    clock = _time()
    present = (clock >= onset) & (clock < offset)
    hum = _hum() * present
    estimate = hum_subtract.estimate_hum(hum + _noise(), RATE, nominal=50.0, evidence=_evidence())
    assert estimate is not None
    away = np.minimum(np.abs(clock - onset), np.abs(clock - offset)) > EDGE_S
    drop = 20 * np.log10(_rms(hum[present & away]) / _rms((hum - estimate)[present & away]))
    assert drop >= 30.0, drop
    assert _rms(estimate[~present & away]) < 0.01 * _rms(_noise()), _rms(estimate[~present & away])


def test_a_block_of_digital_zeros_reads_no_series():
    rate = 8000
    frame = int(round(hum_subtract.FRAME_S * rate))
    caps = hum_subtract.series_caps(np.zeros(4 * rate), rate, 50.0, np.array([1.0, 2.0]), np.array([0, frame]), np.array([0, 0]), frame)
    assert caps.tolist() == [[0.0, 0.0]]


def test_a_held_note_on_one_line_of_a_hum_free_span_is_not_hum():
    clock = _time()
    note = ((clock >= 10.0) & (clock < 20.0)) * 0.05 * np.sin(2 * np.pi * 150.0 * clock)
    assert hum_subtract.estimate_hum(note + _noise(), RATE, nominal=50.0) is None


def test_the_local_caps_cost_about_a_tenth_of_one_fit_pass():
    clock = _time()
    signal = _hum() * (clock >= 15.0) + _noise()
    frame = int(round(hum_subtract.FRAME_S * RATE))
    starts = hum_subtract.frame_starts(len(signal), frame, frame // 2)
    harmonics = np.array([1.0, 2.0, 3.0])

    def best(call):
        times = []
        for _ in range(3):
            began = time.perf_counter()
            call()
            times.append(time.perf_counter() - began)
        return min(times)

    fit = best(lambda: hum_subtract.fit_frames(signal, 2 * np.pi * 50.0 * clock, harmonics, starts, frame))
    caps = best(lambda: hum_subtract.quiet_caps(signal, RATE, 50.0, harmonics, starts, frame))
    assert caps <= 0.25 * fit, (caps, fit)


def test_only_the_run_of_blocks_reaching_an_end_of_the_span_keeps_its_caps():
    blocks = np.array([[1.0, 0.0], [0.0, 0.0], [2.0, 1.0], [0.0, 0.0], [3.0, 3.0], [4.0, 0.0]])
    kept = hum_subtract.edge_runs(blocks)
    assert kept.tolist() == [[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [3.0, 3.0], [4.0, 0.0]]
    assert not hum_subtract.edge_runs(blocks[1:4]).any()
    chance = np.array([[1.0, 1.0], [0.0, 0.0], [1e-3, 1e-3]])
    assert hum_subtract.edge_runs(chance).tolist() == [[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]]


def _note(clock, hz, gate, levels=(0.03, 0.015, 0.01)):
    return gate * sum(level * np.sin(2 * np.pi * hz * k * clock) for k, level in enumerate(levels, start=1))


@pytest.mark.parametrize("hz, seconds", [(50.0, 9.0), (50.0, 20.0), (50.3, 12.0)])
def test_a_held_bass_note_at_an_end_of_a_hum_free_span_is_kept(hz, seconds):
    clock = _time()
    note = _note(clock, hz, clock >= SECONDS - seconds)
    estimate = hum_subtract.estimate_hum(note + _noise(), RATE, nominal=50.0, evidence=_evidence())
    kept = 1.0 if estimate is None else 1.0 - _rms(estimate) / _rms(note)
    assert kept >= 0.9, kept


def test_a_quiet_detuned_note_at_an_end_is_kept_on_its_frequency_alone():
    clock = _time()
    note = _note(clock, 50.3, clock < 12.0, (0.008, 0.005, 0.004))
    assert hum_subtract.estimate_hum(note + _noise(), RATE, nominal=50.0, evidence=_evidence()) is None


@pytest.mark.parametrize("seconds, at_end", [(3.5, True), (4.5, False), (6.0, True)])
def test_hum_on_a_short_run_at_an_end_of_the_span_is_found(seconds, at_end):
    clock = _time()
    present = clock >= SECONDS - seconds if at_end else clock < seconds
    hum = _hum() * 0.3 * present
    reference = [(hz, 0.3 * level) for hz, level in _evidence()]
    estimate = hum_subtract.estimate_hum(hum + _noise(), RATE, nominal=50.0, evidence=reference)
    assert estimate is not None
    drop = 20 * np.log10(_rms(hum[present]) / _rms((hum - estimate)[present]))
    assert drop >= 20.0, drop
