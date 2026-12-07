"""Second review of the wow correction (`modules/wow_correct.py`): held notes, the slope, the steady test, the ramp."""

import math

import numpy as np
import pytest

from modules import wow_correct

NOTES_HZ = np.array([220.0, 330.0, 440.0, 523.0, 392.0, 294.0])
WHINE_AMP = 0.003


def _music(rate, depth, wow_hz, line_hz, snr_db, steady=False, seconds=15.0):
    """Held notes changing every 1.5 s of material, side by side, under wow; the line whine at `snr_db` in +-200 Hz."""
    times = np.arange(int(rate * seconds)) / rate
    speed = 1.0 + depth * np.sin(2.0 * math.pi * wow_hz * times)
    tau = np.cumsum(speed) / rate
    phase = np.cumsum(2.0 * math.pi * NOTES_HZ[(tau // 1.5).astype(int) % len(NOTES_HZ)] * speed / rate)
    whine = WHINE_AMP * np.sin(2.0 * math.pi * line_hz * (times if steady else tau))
    sigma = math.sqrt(WHINE_AMP**2 / 2.0 / 10.0 ** (snr_db / 10.0) * (rate / 2.0) / 200.0)
    noise = sigma * np.random.default_rng(7).standard_normal(len(times))
    return 0.3 * np.sin(phase) + 0.1 * np.sin(2.0 * phase) + whine + noise


def _slope(monkeypatch, mono, rate):
    """`(refusal, slope)` of the programme against the whine."""
    seen = []
    agreement = wow_correct._agreement
    monkeypatch.setattr(
        wow_correct, "_agreement", lambda prog, ref: seen.append(np.sum(prog * ref) / np.sum(ref**2)) or agreement(prog, ref)
    )
    track = wow_correct.track_whine(mono, rate)
    return wow_correct.refusal(track, mono, rate), (seen[0] if seen else None)


def test_adjacent_held_notes_stay_separate_runs():
    pitch = np.concatenate([np.full(10, 220.0), np.full(10, 330.0)])
    assert [run.tolist() for run in wow_correct.held_runs(pitch)] == [list(range(10)), list(range(10, 20))]


@pytest.mark.parametrize("rate", [44100, 48000])
@pytest.mark.parametrize("line_hz", wow_correct.LINE_RATES_HZ)
@pytest.mark.parametrize("depth, wow_hz", [(0.001, 0.5), (0.003, 2.0), (0.005, 4.0), (0.002, 1.0)])
def test_music_with_adjacent_held_notes_is_accepted(monkeypatch, rate, line_hz, depth, wow_hz):
    """Joined into one run, every music scene was refused (48 of 48, r -0.03 to 0.02)."""
    reason, slope = _slope(monkeypatch, _music(rate, depth, wow_hz, line_hz, 20.0), rate)
    assert reason == ""
    assert 0.9 <= slope <= 1.1


@pytest.mark.parametrize("depth", [0.003, 0.005])
def test_the_slope_holds_near_one_at_4_hz(monkeypatch, depth):
    """A rectangular mean of the whine against the Hann-framed pitch read slope 2.05, past `SLOPE_RANGE`."""
    _reason, slope = _slope(monkeypatch, _music(48000, depth, 4.0, 15625.0, 20.0), 48000)
    assert wow_correct.SLOPE_RANGE[0] <= slope <= wow_correct.SLOPE_RANGE[1]
    assert abs(slope - 1.0) < 0.1


@pytest.mark.parametrize("rate", [44100, 48000])
def test_a_steady_whine_at_10_db_is_refused_as_steady(rate):
    """At 10 dB the tracker's noise alone read 2.06e-4 against `MIN_WOW` 2e-4: the steady test scales with it."""
    mono = _music(rate, 0.003, 2.0, 15625.0, 10.0, steady=True)
    track = wow_correct.track_whine(mono, rate)
    assert track.wow < wow_correct.STEADY_MARGIN * track.noise
    assert wow_correct.refusal(track, mono, rate).startswith("steady")


def test_wow_at_10_db_stands_over_the_tracker_noise():
    track = wow_correct.track_whine(_music(48000, 0.001, 2.0, 15625.0, 10.0), 48000)
    assert track.wow > wow_correct.STEADY_MARGIN * track.noise


def test_a_track_without_lock_reads_no_noise():
    baseband = np.zeros(3000, dtype=complex)
    assert wow_correct.tracker_noise(baseband, np.zeros(3000), 1500.0, 15625.0) == 0.0


def _ramp_weight():
    """`(weight, ramp)`: the tracked speed's weight around a 2 s loss of lock at 1.5 kHz, and `HOLD_RAMP_S` in samples."""
    rate = 1500.0
    locked = np.ones(12000, dtype=bool)
    locked[6000:9000] = False
    return wow_correct.lock_weight(locked, rate), int(wow_correct.HOLD_RAMP_S * rate)


def test_the_lock_loss_ramp_lasts_hold_ramp_s_each_side():
    """The plan's 1 s each side; the window of `HOLD_RAMP_S` alone ramped over 0.5 s."""
    weight, ramp = _ramp_weight()
    assert wow_correct.HOLD_RAMP_S == 1.0
    outside = weight[[6000 - ramp - 5, 9000 + ramp + 5]]
    halfway = weight[[6000 - ramp // 2, 9000 + ramp // 2]]
    assert np.all(outside == 1.0)
    assert np.all((halfway > 0.0) & (halfway < 1.0))


def test_the_lock_loss_ramp_falls_to_zero_inside_the_loss():
    weight, ramp = _ramp_weight()
    assert np.all(weight[6000:9000] == 0.0)
    start = 6000 - ramp
    assert np.all(np.diff(weight[start:6000]) <= 1e-12)


if __name__ == "__main__":
    pytest.main([__file__])
