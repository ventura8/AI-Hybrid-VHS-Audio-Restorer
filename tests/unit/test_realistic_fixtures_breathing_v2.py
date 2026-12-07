"""The opt-in `breathing_v2` class (`make_realistic_fixtures_v2.py --breathing-v2 DRAWS`).

`breathing` lifts the floor 0.17-0.39 dB, under a clean file's own wobble; `breathing_v2`
lifts the hiss itself 6-12 dB at the programme's peaks, 0.5 dB per dB, and lets it fall back
in 0.2-0.5 s. What has to hold: the law as drawn, the slow release, `breathing` keeping its
bytes, and no fixture of it unless asked for.
"""

from unittest.mock import patch

import numpy as np

from scripts import make_realistic_fixtures_v2 as gen
from scripts import measure_defect_map
from scripts import realistic_defects as defects

RATE = 44100


def _bursts(seconds=8):
    """Loud 1 kHz bursts of 1 s with 1 s of silence between them."""
    time = np.arange(seconds * RATE) / RATE
    gate = (np.floor(time) % 2 == 0).astype(np.float64)
    return (0.3 * gate * np.sin(2 * np.pi * 1000 * time)).astype(np.float32)


def _lift(part, hiss):
    return 10.0 * np.log10(1.0 + np.mean(part.astype(np.float64) ** 2) / hiss**2)


def _lifts(seed, margin_db=15.0):
    """(lift in dB over the loud bursts, just after them, late in the silences) of the breath alone."""
    programme = _bursts()
    noise = np.random.default_rng(1).normal(0.0, 1.0, 4 * RATE).astype(np.float32)
    breath = defects.inject_breathing_v2(programme, RATE, noise, np.random.default_rng(seed), margin_db) - programme
    hiss = float(np.sqrt(np.mean(programme.astype(np.float64) ** 2))) / 10.0 ** (margin_db / 20.0)
    halves = breath.reshape(-1, RATE)
    loud_frames, quiet_frames = np.arange(RATE // 4, RATE), np.arange(RATE)
    loud = halves[0::2][:, loud_frames]
    after = halves[1::2][:, quiet_frames < RATE // 10]
    late = halves[1::2][:, quiet_frames >= int(0.9 * RATE)]
    return _lift(loud, hiss), _lift(after, hiss), _lift(late, hiss)


def test_the_breath_lifts_the_hiss_six_to_twelve_db_and_holds_it_after_the_word():
    for seed in range(6):
        loud, after, late = _lifts(seed)
        assert 6.0 - 0.5 <= loud <= 12.0 + 0.5
        assert after > 3.0
        assert late < after


def _drawn_law(seed):
    """The (peak lift, range, release) `inject_breathing_v2` hands the compander floor for `seed`."""
    seen = []

    def record(*args):
        seen.append(args[-1])
        return args[0]

    with patch.object(defects, "_compander_floor", record):
        defects.inject_breathing_v2(np.zeros(RATE, dtype=np.float32), RATE, np.ones(RATE), np.random.default_rng(seed), 15.0)
    return seen[0]


def test_the_law_is_two_to_one_with_a_slow_release():
    constants = (defects.BREATHING_V2_LIFT_DB, defects.BREATHING_V2_SLOPE, defects.BREATHING_V2_RELEASE_S)
    assert constants == ((6.0, 12.0), 0.5, (0.2, 0.5))
    peaks, spans, releases = np.array([_drawn_law(seed) for seed in range(20)]).T
    assert np.allclose(spans, 2.0 * peaks)
    assert np.all((releases >= 0.2) & (releases <= 0.5))


def test_breathing_keeps_its_constants():
    assert (defects.BREATHING_DB, defects.BREATHING_RELEASE_S) == (10.0, 0.4)


def test_the_class_is_opt_in_and_read_as_a_pump():
    run = (4242, 0, {})
    assert gen._breathing_v2_of([], None, 0, [], [], run) == []
    assert gen.BREATHING_V2_CLASSES == {"breathing_v2": ("breathingv2",)}
    assert "breathingv2" in measure_defect_map.LABELS["pump"]


def test_asking_for_it_draws_on_its_own_stream():
    seen = []

    def build(*args):
        seen.append((args[5].integers(1 << 30), args[6], args[7]))
        return ["record"]

    with patch.object(gen, "_build_pump_wow", build):
        records = gen._breathing_v2_of([], None, 0, [], [], (4242, 3, {"breathing_v2": 2}))
    assert records == ["record"]
    assert seen == [(np.random.default_rng([4249, 3]).integers(1 << 30), 2, gen.BREATHING_V2_CLASSES)]


def _band_db(signal, low, high):
    spectrum = np.abs(np.fft.rfft(signal.astype(np.float64))) ** 2
    freqs = np.fft.rfftfreq(len(signal), 1.0 / RATE)
    return 10.0 * np.log10(np.mean(spectrum[(freqs >= low) & (freqs < high)]))


def _band_limited(seconds=4, top_hz=12000.0):
    white = np.random.default_rng(3).normal(0.0, 1.0, seconds * RATE)
    spectrum = np.fft.rfft(white)
    spectrum[np.fft.rfftfreq(len(white), 1.0 / RATE) >= top_hz] *= 10.0 ** (-40.0 / 20.0)
    return np.fft.irfft(spectrum, len(white)).astype(np.float32)


def test_the_full_band_noise_holds_hiss_to_twenty_kilohertz_and_keeps_the_band_below():
    noise = _band_limited()
    full = defects.full_band_noise(noise, RATE, np.random.default_rng(0))
    reference = _band_db(noise, 6000.0, 10000.0)
    assert _band_db(noise, 14000.0, 20000.0) < reference - 30.0
    assert abs(_band_db(full, 14000.0, 20000.0) - (reference - 3.0 * np.log2(1.7))) < 1.5
    low = np.fft.rfftfreq(len(noise), 1.0 / RATE) < defects.FULL_BAND_FROM_HZ
    assert np.allclose(np.fft.rfft(full)[low], np.fft.rfft(noise)[low], atol=1e-2)


def test_the_full_band_class_is_opt_in_on_its_own_stream():
    assert not gen._breathing_v2_fullband_of([], None, 0, [], [], (4242, 0, {}))
    assert gen.BREATHING_V2_FULLBAND_CLASSES == {"breathing_v2_fullband": ("breathingv2",)}
    seen = []

    def build(*args):
        seen.append((len(args[3]), args[5].integers(1 << 30), args[6], args[7]))
        return ["record"]

    with patch.object(gen, "_build_pump_wow", build):
        records = gen._breathing_v2_fullband_of([], None, 0, [_band_limited(1)], [], (4242, 3, {"breathing_v2_fullband": 2}))
    assert records == ["record"]
    expected = np.random.default_rng([4250, 3])
    defects.full_band_noise(_band_limited(1), RATE, expected)
    assert seen == [(1, expected.integers(1 << 30), 2, gen.BREATHING_V2_FULLBAND_CLASSES)]
