"""The note guard of modules/hum_subtract.py with a cap that follows the hum's level (review of ee13c2c7).

Hum 0.002 at 50, 100 and 150 Hz under noise 0.01 over 60 s at 16 kHz, a note on 150 Hz. ee13c2c7 read each 10 s
window's quiet frames and spread the largest cap over +-5 s: a note of 9 s or more became its window's quiet
level, a crescendo was eaten, and programme just after a hum step-down took the loud cap.
"""

import time

import numpy as np
import pytest

from modules import hum_subtract

RATE = 16000
SECONDS = 60.0
HARMONICS = np.array([1.0, 2.0, 3.0])


def _time():
    return np.arange(int(SECONDS * RATE)) / RATE


def _hum(amplitude):
    clock = _time()
    return amplitude * sum(np.sin(2 * np.pi * 50.0 * k * clock) for k in (1, 2, 3))


def _noise():
    return 0.01 * np.random.default_rng(0).standard_normal(int(SECONDS * RATE))


def _line(signal, start, end):
    """The 150 Hz amplitude of `signal` between `start` and `end` seconds."""
    piece = signal[slice(int(start * RATE), int(end * RATE))]
    clock = np.arange(len(piece)) / RATE
    return 2 * abs(np.mean(piece * np.exp(-2j * np.pi * 150.0 * clock)))


def _subtracted(signal, mains=50.0):
    estimate = hum_subtract.fit_hum(signal, RATE, mains, HARMONICS)
    return signal - (0.0 if estimate is None else estimate)


@pytest.mark.parametrize("seconds", [9.0, 12.0, 20.0, 38.0])
def test_a_held_note_of_any_length_keeps_itself(seconds):
    """ee13c2c7 kept 0.001 of a held note of 9 s or more; before it, 0.984."""
    clock = _time()
    note = np.where((clock >= 20.0) & (clock < 20.0 + seconds), 0.05, 0.0) * np.sin(2 * np.pi * 150.0 * clock)
    out = _subtracted(_hum(0.002) + _noise() + note)
    assert _line(out, 22.0, 18.0 + seconds) >= 0.95 * 0.05


def test_a_crescendo_note_keeps_itself():
    """A note rising 0.005 to 0.08 over 15 s: ee13c2c7 kept 0.000 of it at 25-30 s; before it, 0.981."""
    clock = _time()
    envelope = np.where((clock >= 20.0) & (clock < 35.0), 0.005 + 0.075 * np.clip((clock - 20.0) / 15.0, 0.0, 1.0), 0.0)
    note = envelope * np.sin(2 * np.pi * 150.0 * clock)
    out = _subtracted(_hum(0.002) + _noise() + note)
    assert _line(out, 25.0, 30.0) >= 0.95 * _line(note, 25.0, 30.0)


def test_a_note_just_after_a_hum_step_down_keeps_itself():
    """Hum 0.04 stepping to 0.002 at 30 s, a 3 s note 0.5 s later: ee13c2c7 kept 0.065 of it; before it, 0.903."""
    clock = _time()
    hum = _hum(np.where(clock < 30.0, 0.04, 0.002))
    note = np.where((clock >= 30.5) & (clock < 33.5), 0.03, 0.0) * np.sin(2 * np.pi * 150.0 * clock + 1.0)
    out = _subtracted(hum + _noise() + note)
    assert _line(out - hum, 31.0, 33.0) >= 0.85 * 0.03


def test_the_rise_is_common_to_the_harmonics_and_bounded():
    caps = np.array([1.0, 2.0, 0.0])
    levels = np.array([[0.5, 1.0, 9.0], [10.0, 40.0, 0.0], [1e6, 1e6, 0.0]])
    rise = hum_subtract.common_rise(levels, caps, 3)
    margin = 10.0 ** (hum_subtract.QUIET_MARGIN_DB / 20.0)
    assert rise == pytest.approx([1.0, 10.0 * margin, 10.0 ** (hum_subtract.RISE_MAX_DB / 20.0)])
    assert hum_subtract.common_rise(levels, np.array([1.0, 0.0, 0.0]), 3).tolist() == [1.0, 1.0, 1.0]
    assert hum_subtract.common_rise(None, caps, 2).tolist() == [1.0, 1.0]


def _pre_ee13c2c7_caps(signal, rate, harmonics, starts, frame):
    """The caps as before ee13c2c7: one quiet read over the whole span."""
    return hum_subtract.window_caps(signal, rate, 50.0, harmonics, starts, frame)


def _best_of_three(call):
    times = []
    for _ in range(3):
        began = time.perf_counter()
        call()
        times.append(time.perf_counter() - began)
    return min(times)


def test_the_caps_cost_at_most_three_times_the_single_read():
    """8 min at 48 kHz, 12 harmonics: ee13c2c7's windows cost about 150 times the single read."""
    rate = 48000
    rng = np.random.default_rng(2)
    count = 8 * 60 * rate
    signal = 0.01 * rng.standard_normal(count) + 0.003 * np.sin(2 * np.pi * 50.0 * np.arange(count) / rate)
    frame = int(round(hum_subtract.FRAME_S * rate))
    starts = hum_subtract.frame_starts(count, frame, frame // 2)
    harmonics = np.arange(1.0, 13.0)
    levels = 0.003 * np.abs(rng.standard_normal((len(starts), len(harmonics))))
    before = _best_of_three(lambda: _pre_ee13c2c7_caps(signal, rate, harmonics, starts, frame))
    now = _best_of_three(lambda: hum_subtract.quiet_caps(signal, rate, 50.0, harmonics, starts, frame, levels))
    assert now <= 3.0 * before, (now, before)


def _harmonic(hz, partials, start=20.0, end=35.0):
    """Partials ((multiple, amplitude, phase), ...) of `hz` sounding from `start` to `end` s."""
    clock = _time()
    gate = (clock >= start) & (clock < end)
    return gate * sum(amplitude * np.sin(2 * np.pi * hz * k * clock + phase) for k, amplitude, phase in partials)


def _kept(out, hum, note, hz):
    piece = slice(int(22.0 * RATE), int(33.0 * RATE))
    clock = np.arange(piece.stop - piece.start) / RATE
    probe = np.exp(-2j * np.pi * hz * clock)
    return abs(np.mean((out - hum)[piece] * probe)) / abs(np.mean(note[piece] * probe))


@pytest.mark.parametrize("mains, detune", [(50.0, 0.0), (50.0, 1.0), (60.0, 0.0), (60.0, 1.0)])
def test_a_bass_note_on_every_hum_line_keeps_itself(mains, detune):
    """A bass note whose partials lift every standing line: c08a573f read its rise as hum and kept 0.62/0.27/0.20
    (in tune) down to 0.52/0.06/0.01 (detuned); with the rise off, 0.905/0.815/0.719."""
    clock = _time()
    hum = 0.002 * sum(np.sin(2 * np.pi * mains * k * clock) for k in (1, 2, 3))
    note = _harmonic(mains + detune, ((1, 0.03, 1.0), (2, 0.015, 2.0), (3, 0.01, 3.0)))
    out = _subtracted(hum + _noise() + note, mains)
    kept = [_kept(out, hum, note, (mains + detune) * k) for k in (1, 2, 3)]
    assert all(value >= floor for value, floor in zip(kept, (0.89, 0.8, 0.69))), kept


def test_a_chord_over_hum_on_two_lines_keeps_itself():
    """49.5 and 147.5 Hz over hum on 50 and 150 Hz: c08a573f kept 0.685 of the 49.5 Hz part; with the rise off,
    0.905."""
    clock = _time()
    hum = 0.002 * (np.sin(2 * np.pi * 50.0 * clock) + np.sin(2 * np.pi * 150.0 * clock))
    note = _harmonic(49.5, ((1, 0.03, 0.0),)) + _harmonic(147.5, ((1, 0.03, 0.0),))
    out = _subtracted(hum + _noise() + note)
    assert _kept(out, hum, note, 49.5) >= 0.85
