"""The sinusoidal near-rate null of the `modules/wow_hum.py` review (a9e4a301): what refuses it.

A hum and a whine wobbling on their own at rates within 10 % of each other reach Fisher's z far above `MIN_Z`
(8.7-9.2 on 30 s scenes) because the Bartlett count cannot tell two sinusoids that drift in and out of phase from
one shared drift. On 30-60 s scenes only the slope range and the 20 ms lag check in `_follows` refuse them, so
loosening either must fail here. On 12 s scenes some are refused earlier by z under `MIN_Z`: seed 4 at 50 Hz
(z 1.6), seed 4 at 60 Hz (z 1.6) and seed 6 at 60 Hz (z 1.0). The generator is the review probe's (0.3 % peak
sinusoidal wobbles at 0.5-3 Hz, the hum's rate 0.9-1.1 times the whine's, a 2nd mains harmonic over hiss), sampled
at 4 kHz so the 60 s scenes stay fast."""

import re
import types

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from modules import wow_correct, wow_hum

RATE = 4000
LINE = 15625.0
DECIMATION = 32
WOBBLE = 0.003
# (seconds, mains Hz, seed) of the nulls whose z clears MIN_Z with the lag inside MAX_LAG_S: the slope refuses them.
SLOPE_REFUSED = [(12.0, 60.0, 5), (30.0, 50.0, 6), (30.0, 50.0, 21), (30.0, 60.0, 6), (30.0, 60.0, 21), (60.0, 50.0, 25)]


def _track(whine, count):
    """A whine track at `DECIMATION` carrying the relative speed `whine` (one value per sample)."""
    index = np.minimum(np.arange(-(-count // DECIMATION)) * DECIMATION, count - 1)
    return types.SimpleNamespace(decimation=DECIMATION, speed=1.0 + whine[index], centre_hz=LINE)


def _sinusoidal_null(seconds, mains, seed):
    """A whine wobbling at f and a hum at 2 x `mains` wobbling on its own at 0.9-1.1 f, any phase, over hiss."""
    rng = np.random.default_rng(seed)
    count = int(RATE * seconds)
    clock = np.arange(count) / RATE
    whine_hz = rng.uniform(0.5, 3.0)
    hum_hz = whine_hz * rng.uniform(0.9, 1.1)
    hum = WOBBLE * np.sin(2 * np.pi * hum_hz * clock + rng.uniform(0, 6.28))
    whine = WOBBLE * np.sin(2 * np.pi * whine_hz * clock)
    mono = 0.01 * np.sin(2 * np.pi * 2 * mains * np.cumsum(1.0 + hum) / RATE) + 0.003 * rng.standard_normal(count)
    return _track(whine, count), mono


def _drift(rng, seconds):
    """A band-limited 0.5-3 Hz relative-speed walk (0.3 % RMS) built at 100 Hz, as the review probe does, as a function of time."""
    count, pad = int(seconds * 100) + 2, 2000
    sos = butter(2, [0.5, 3.0], btype="band", fs=100, output="sos")
    walk = sosfiltfilt(sos, rng.standard_normal(count + 2 * pad))[pad:-pad]
    walk *= WOBBLE / np.std(walk)
    return lambda times: np.interp(times, np.arange(count) / 100.0, walk)


def _delayed_hum(seconds, lag_s):
    """A hum carrying the whine's own drift `lag_s` late: in range on z and slope, refused on lag alone."""
    rng = np.random.default_rng(7)
    drift = _drift(rng, seconds + 1.0)
    count = int(RATE * seconds)
    clock = np.arange(count) / RATE + 0.5
    mono = 0.01 * np.sin(2 * np.pi * 100.0 * np.cumsum(1.0 + drift(clock - lag_s)) / RATE)
    mono += 0.003 * rng.standard_normal(count)
    return _track(drift(clock), count), mono


def _reading(track, mono):
    hum = wow_hum.strongest_hum(mono, RATE, LINE)
    return hum["hz"], wow_hum.compare(track, hum, RATE)


def _follow_refusal(reason):
    """(z, slope, lag in ms) of the follow check's refusal `reason`; fails on any other reason."""
    found = re.search(r"does not follow it, z (-?[\d.]+), slope (-?[\d.]+), lag (-?\d+) ms$", reason)
    assert found is not None, reason
    return tuple(float(value) for value in found.groups())


def _slope_or_lag_out(slope, lag_ms):
    """Whether the slope sits outside `SLOPE_RANGE` or the lag past `MAX_LAG_S`."""
    slope_out = not wow_correct.SLOPE_RANGE[0] <= slope <= wow_correct.SLOPE_RANGE[1]
    return slope_out or abs(lag_ms) > wow_hum.MAX_LAG_S * 1000


@pytest.mark.parametrize("seconds", [12.0, 30.0, 60.0])
@pytest.mark.parametrize("mains", [50.0, 60.0])
@pytest.mark.parametrize("seed", [4, 6, 7])
def test_sinusoidal_near_rate_null_is_refused(seconds, mains, seed):
    track, mono = _sinusoidal_null(seconds, mains, seed)
    assert _reading(track, mono)[0] == 2 * mains
    z, slope, lag_ms = _follow_refusal(wow_hum.hum_refusal(track, mono, RATE))
    assert z < wow_hum.MIN_Z or _slope_or_lag_out(slope, lag_ms)


def _assert_refused_on_slope_alone(z, slope, lag):
    """z and the lag pass, and `_follows` still refuses: the slope is the reason."""
    assert z >= wow_hum.MIN_Z
    assert abs(lag) <= wow_hum.MAX_LAG_S
    assert not wow_hum._follows(z, slope, lag)


@pytest.mark.parametrize("seconds, mains, seed", SLOPE_REFUSED)
def test_high_z_nulls_are_refused_by_the_slope_alone(seconds, mains, seed, monkeypatch):
    """z alone would accept these: the slope range is what refuses them, and a wider range accepts them."""
    track, mono = _sinusoidal_null(seconds, mains, seed)
    z, slope, lag = _reading(track, mono)[1]
    _assert_refused_on_slope_alone(z, slope, lag)
    _, refused_slope, _ = _follow_refusal(wow_hum.hum_refusal(track, mono, RATE))
    assert not wow_correct.SLOPE_RANGE[0] <= refused_slope <= wow_correct.SLOPE_RANGE[1]
    monkeypatch.setattr(wow_correct, "SLOPE_RANGE", (0.0, wow_correct.SLOPE_RANGE[1]))
    assert wow_hum._follows(z, slope, lag)
    assert wow_hum.hum_refusal(track, mono, RATE) == ""


@pytest.mark.parametrize("seconds", [12.0, 30.0, 60.0])
def test_a_late_hum_is_refused_by_the_lag_alone(seconds, monkeypatch):
    """A 40 ms late hum passes z and the slope: the lag check is what refuses it, and a wider one accepts it."""
    track, mono = _delayed_hum(seconds, 0.04)
    z, slope, lag = _reading(track, mono)[1]
    assert ((z >= wow_hum.MIN_Z), (wow_correct.SLOPE_RANGE[0] <= slope <= wow_correct.SLOPE_RANGE[1])) == (True, True)
    assert abs(lag) > wow_hum.MAX_LAG_S
    assert "lag" in wow_hum.hum_refusal(track, mono, RATE)
    monkeypatch.setattr(wow_hum, "MAX_LAG_S", 0.05)
    assert wow_hum.hum_refusal(track, mono, RATE) == ""


def test_the_guard_is_pinned():
    """The values the tests above rely on; loosening one re-opens the near-rate null."""
    assert wow_correct.SLOPE_RANGE == (0.5, 2.0)
    assert wow_hum.MAX_LAG_S == 0.02
    assert wow_hum.MIN_Z == 2.0


if __name__ == "__main__":
    pytest.main([__file__, "-q", "--no-cov"])
