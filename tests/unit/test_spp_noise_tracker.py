"""The speech-presence-probability noise tracker (Gerkmann and Hendriks 2012): it follows a noise step, not speech."""

import numpy as np

from modules import spp_noise_tracker as spp

RATE = 44100


def _level_db(noise):
    return 10.0 * np.log10(noise.mean(axis=1))


def _noise(seconds, level, seed):
    return np.random.default_rng(seed).normal(0.0, level, int(seconds * RATE))


def test_the_frame_is_32_ms_with_a_half_frame_hop():
    assert spp.frame_length(RATE) == 1412
    assert abs(spp.hop_seconds(RATE) - 0.016) < 1e-4
    assert spp.frame_length(100) == 16


def test_the_tracker_follows_a_noise_step_within_half_a_second():
    before, after = _noise(3.0, 3e-3, 1), _noise(3.0, 6e-3, 2)
    noise, _freqs = spp.track(np.concatenate([before, after]), RATE)
    truth = 10.0 * np.log10(np.mean(spp.periodogram(after, RATE)[0]))
    step = int(3.0 / spp.hop_seconds(RATE))
    level = _level_db(noise)
    # 6 dB up: within 2 dB of the new level 0.5 s after the step (the estimator sits about 1 dB under on white noise).
    assert abs(level[step + int(0.5 / spp.hop_seconds(RATE))] - truth) < 2.0
    assert level[step - 2] < truth - 4.0


def test_the_tracker_does_not_follow_speech_bursts():
    t = np.arange(6 * RATE) / RATE
    hiss = _noise(6.0, 3e-3, 3)
    voice = sum(np.sin(2 * np.pi * 150.0 * k * t) / k for k in range(1, 25)) * ((t // 0.3) % 2 == 1)
    noise, _freqs = spp.track(hiss + 0.3 * voice, RATE)
    truth = 10.0 * np.log10(np.mean(spp.periodogram(hiss, RATE)[0]))
    # Bursts 30 dB over the hiss: the estimate never climbs past the hiss itself.
    assert np.max(_level_db(noise)) < truth + 1.0


def test_a_stereo_span_is_read_as_its_channels_mean_power():
    mono = _noise(1.0, 3e-3, 4)
    stereo = np.stack([mono, mono], axis=1)
    assert np.allclose(spp.periodogram(stereo, RATE)[0], spp.periodogram(mono, RATE)[0])


def test_too_short_a_span_tracks_nothing():
    noise, freqs = spp.track(np.zeros(100), RATE)
    assert noise.shape == (0, len(freqs))


def test_a_given_start_is_used_and_the_probability_caps_under_a_held_step():
    tracker = spp.SppNoiseTracker(np.full(4, 1e-6))
    for _ in range(80):
        tracker.update(np.full(4, 1.0))
    # Held over 0.99 for long enough, the cap lets the estimate climb to a step the probability reads as speech.
    assert tracker.noise[0] > 1e-3
    assert np.allclose(spp.initial_from(np.ones((3, 2)) * 2.0), 2.0)
