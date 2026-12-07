"""The shared ISO 226 stretch reading and line prominence read bit for bit as the copies they replaced."""

import numpy as np
import pytest
import scipy.signal

from modules import hum_evidence, mains_audible, mains_spectra, mains_vote
from modules.ear import auditory, hiss_floor, hum_line, iso226
from modules.spectral_denoise import QUIET_FRACTION, frame_powers

RATE = 44100


def _old_stretch_spectra(signal_data, sample_rate):
    """`mains_audible.stretch_spectra` before the shared module."""
    low = scipy.signal.resample_poly(np.asarray(signal_data, dtype=np.float64), 2000, int(sample_rate))
    count = (len(low) - 4000) // 2000 + 1
    freqs = np.fft.rfftfreq(4000, 1.0 / 2000)
    if count < 1:
        return freqs, np.zeros((0, len(freqs))), np.zeros(0)
    window = np.hanning(4000)
    stretches = np.lib.stride_tricks.sliding_window_view(low, 4000)[::2000][:count]
    power = 2.0 / (4000 * np.sum(window**2)) * np.abs(np.fft.rfft(stretches * window, axis=1)) ** 2
    return freqs, power, np.sqrt(np.mean(stretches**2, axis=1))


def _old_quiet_spectra(mono, rate):
    """`hum_line.quiet_spectra` before the shared module: (freqs, quiet power) or None."""
    low = scipy.signal.resample_poly(mono, 2000, int(rate))
    if len(low) < 4000:
        return None
    window = np.hanning(4000)
    stretches = np.lib.stride_tricks.sliding_window_view(low, 4000)[::2000]
    power = 2.0 / (4000 * np.sum(window**2)) * np.abs(np.fft.rfft(stretches * window, axis=1)) ** 2
    level = np.mean(stretches**2, axis=1)
    quiet = level <= np.quantile(level, 0.3)
    return np.fft.rfftfreq(4000, 1.0 / 2000), power[quiet]


def _old_spl_offset_db(signal_data):
    """Both modules' `spl_offset_db` before the shared module."""
    loud = auditory.loud_frame_power(np.asarray(signal_data, dtype=np.float64)[:, np.newaxis])
    return float(hiss_floor.L_CRIT_DB - 10.0 * np.log10(loud))


def _old_vote_prominence(power, index):
    """`mains_vote._line_prominence_db` before the shared module."""
    peak_rows = np.arange(max(index - 1, 0), index + 2)
    floor_rows = np.r_[np.arange(max(index - 30, 0), max(index - 2, 0)), np.arange(index + 3, index + 33)]
    peak = power.take(peak_rows, axis=0).max(axis=0) + 1e-20
    floor = np.median(power.take(floor_rows, axis=0), axis=0) + 1e-20
    return 10.0 * np.log10(peak / floor)


def _old_vote_quiet_prominence(signal_data, sample_rate, line_hz):
    """`mains_vote.quiet_frame_prominence_db` before the shared module."""
    freqs, quiet = mains_vote._quiet_frames(signal_data, sample_rate)
    if quiet is None:
        return 0.0
    index = int(np.argmin(np.abs(freqs - line_hz)))
    return float(np.median(_old_vote_prominence(quiet, index)))


def _old_evidence_prominence(mono_signal, sample_rate, line_hz):
    """`hum_evidence.quiet_frame_prominence_db` before the shared module."""
    freqs, power, level = frame_powers(mono_signal, sample_rate)
    if power is None:
        return 0.0
    quiet = power[:, level <= np.quantile(level, QUIET_FRACTION)]
    index = int(np.argmin(np.abs(freqs - line_hz)))
    peak_rows = np.arange(max(index - 1, 0), index + 2)
    below = np.arange(max(index - 33, 0), max(index - 3 + 1, 0))
    floor_rows = np.r_[below, np.arange(index + 3, index + 33)]
    floor_rows = floor_rows[floor_rows < len(freqs)]
    peak = quiet.take(peak_rows, axis=0).max(axis=0) + 1e-20
    floor = np.median(quiet.take(floor_rows, axis=0), axis=0) + 1e-20
    return float(np.median(10.0 * np.log10(peak / floor)))


def _signal(seconds, seed, hum_hz=50.0, rate=RATE):
    """Noise whose level steps every second, plus a hum line and a partial."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * rate)) / rate
    envelope = np.repeat(rng.uniform(0.01, 0.3, int(np.ceil(seconds))), rate)[: len(t)]
    return envelope * rng.standard_normal(len(t)) + 0.01 * np.sin(2 * np.pi * hum_hz * t) + 0.05 * np.sin(2 * np.pi * 440.0 * t)


SIGNALS = [(1.5, 0), (2.5, 1), (12.0, 2), (40.0, 3)]


@pytest.mark.parametrize("seconds,seed", SIGNALS)
def test_stretch_spectra_bit_identical(seconds, seed):
    signal = _signal(seconds, seed)
    for new, old in zip(mains_audible.stretch_spectra(signal, RATE), _old_stretch_spectra(signal, RATE)):
        np.testing.assert_array_equal(new, old)


@pytest.mark.parametrize("seconds,seed", SIGNALS)
def test_quiet_spectra_bit_identical(seconds, seed):
    signal = _signal(seconds, seed, 60.0)
    new, old = hum_line.quiet_spectra(signal, RATE), _old_quiet_spectra(signal, RATE)
    if old is None:
        assert new is None
        return
    np.testing.assert_array_equal(new.freqs, old[0])
    np.testing.assert_array_equal(new.power, old[1])


def test_blocks_match_whole_array(monkeypatch):
    monkeypatch.setattr(iso226, "BLOCK_STRETCHES", 3)
    signal = _signal(12.0, 5)
    np.testing.assert_array_equal(mains_audible.stretch_spectra(signal, RATE)[1], _old_stretch_spectra(signal, RATE)[1])
    np.testing.assert_array_equal(hum_line.quiet_spectra(signal, RATE).power, _old_quiet_spectra(signal, RATE)[1])


def test_spl_offset_and_iso226_shared():
    signal = _signal(12.0, 4)
    assert mains_audible.spl_offset_db(signal) == _old_spl_offset_db(signal) == hum_line.spl_offset_db(signal)
    for freq in (10.0, 50.0, 56.0, 100.0, 1000.0):
        assert mains_audible.iso226_threshold_db(freq) == hum_line.iso226_threshold_db(freq) == iso226.iso226_threshold_db(freq)


@pytest.mark.parametrize("seconds,seed,line_hz", [(0.05, 0, 50.0), (12.0, 1, 50.0), (12.0, 2, 60.0), (30.0, 3, 100.0), (12.0, 4, 3.0)])
def test_quiet_frame_prominence_bit_identical(seconds, seed, line_hz):
    signal = _signal(seconds, seed, line_hz)
    assert mains_vote.quiet_frame_prominence_db(signal, RATE, line_hz) == _old_vote_quiet_prominence(signal, RATE, line_hz)
    assert hum_evidence.quiet_frame_prominence_db(signal, RATE, line_hz) == _old_evidence_prominence(signal, RATE, line_hz)


def test_line_prominence_on_psd_bit_identical():
    psd = np.random.default_rng(7).uniform(0.1, 1.0, 400)
    for index in (0, 1, 2, 40, 300):
        assert mains_spectra.line_prominence_db(psd, index) == _old_vote_prominence(psd, index)
