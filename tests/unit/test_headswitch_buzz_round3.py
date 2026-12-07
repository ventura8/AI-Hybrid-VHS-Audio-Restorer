"""Round 3 of the head-switch buzz detector: trains off the field rate, a train's ends, wow and non-finite samples.

White noise at 0.05 RMS with one-sample clicks at 48 kHz, as the reviewer's probes built them.
"""

import numpy as np
import pytest

from modules import headswitch_buzz

PAL_FIELD = 50.0

REVIEW_RATE = 48000


def _clicks(seconds, click_rate, start=0.0, stop=None, wow=0.0, amplitude=0.3):
    """White noise at 0.05 RMS with a one-sample click at `click_rate` from `start` to `stop`, its period under wow at 0.5 Hz."""
    signal = 0.05 * np.random.default_rng(1).standard_normal(int(seconds * REVIEW_RATE))
    instants, time = [], start
    while time < (seconds if stop is None else stop):
        instants.append(int(time * REVIEW_RATE))
        time += (1.0 / click_rate) * (1.0 + wow * np.sin(2 * np.pi * 0.5 * time))
    signal[instants] += amplitude
    return signal, np.asarray(instants)


def _off_clicks(found, instants, tolerance=10):
    """How many located glitches sit farther than `tolerance` from every click."""
    return int(np.count_nonzero(np.min(np.abs(found[:, None] - instants[None, :]), axis=1) > tolerance))


@pytest.mark.parametrize("click_rate", [25.0, 75.0, 100.0])
def test_a_click_train_off_the_field_rate_is_not_a_train(click_rate):
    """A train at half, 1.5x or twice the field rate does not land once on every field, so it is refused."""
    signal, _instants = _clicks(5.0, click_rate)
    assert headswitch_buzz.detect(signal, REVIEW_RATE) is None


def test_no_field_is_interpolated_after_the_train_stops():
    """2 s of train and 8 s of noise: every located glitch is one of the train's clicks."""
    signal, instants = _clicks(10.0, PAL_FIELD, stop=2.0)
    found = headswitch_buzz.detect(signal, REVIEW_RATE)[0]
    assert _off_clicks(found, instants) == 0
    assert found.max() < 2.0 * REVIEW_RATE + 20


def test_the_noise_between_two_trains_is_not_interpolated():
    """The train, 3 s of noise, the train again: round 2 interpolated 62 noise fields there, 24 after the first train."""
    signal, instants = _clicks(10.0, PAL_FIELD)
    gap = (instants > 4 * REVIEW_RATE) & (instants < 7 * REVIEW_RATE)
    signal[instants[gap]] -= 0.3
    found = headswitch_buzz.detect(signal, REVIEW_RATE)[0]
    assert _off_clicks(found, instants[~gap]) <= 10
    assert not np.any((found > 4 * REVIEW_RATE + 20) & (found < 6 * REVIEW_RATE))


@pytest.mark.parametrize("wow", [0.001, 0.003])
def test_a_train_under_wow_is_found(wow):
    """Wow of 0.1-0.3 % at 0.5 Hz (up to 15-45 samples off the straight phase line) leaves the train found."""
    signal, instants = _clicks(20.0, PAL_FIELD, wow=wow)
    found = headswitch_buzz.detect(signal, REVIEW_RATE)
    assert found is not None
    recall = np.mean(np.min(np.abs(instants[:, None] - found[0][None, :]), axis=1) <= 10)
    assert recall >= 0.95
    assert _off_clicks(found[0], instants) <= 0.02 * len(instants)


def test_a_non_finite_sample_refuses_the_span_alone():
    """One NaN sample makes no train and raises nothing, so the stage is not skipped for every span."""
    signal, _instants = _clicks(5.0, PAL_FIELD)
    signal[1000] = np.nan
    assert headswitch_buzz.detect(signal, REVIEW_RATE) is None
    assert headswitch_buzz.repair(signal, 0, len(signal), REVIEW_RATE) is None


def test_a_weak_train_under_wow_interpolates_no_programme():
    """Glitch 0.15 under 0.1 % wow: round 3's wide search put 215 of 1,000 fields on noise; the tracked phase none."""
    signal, instants = _clicks(20.0, PAL_FIELD, wow=0.001, amplitude=0.15)
    found = headswitch_buzz.detect(signal, REVIEW_RATE)
    false_repairs = 0 if found is None else _off_clicks(found[0], instants)
    assert false_repairs <= 0.05 * len(instants)


def test_retrack_finds_each_glitch_once_on_its_neighbours_phase():
    """A field found off its train is moved back onto the phase its neighbours carry."""
    envelope = np.zeros(10_000)
    truth = np.arange(100, 9_900, 960)
    envelope[truth] = 5.0
    envelope[truth[4] + 20] = 9.0
    found = truth.copy()
    found[4] += 20
    assert np.array_equal(headswitch_buzz.retrack(envelope, found, 960.0, 2), truth)
