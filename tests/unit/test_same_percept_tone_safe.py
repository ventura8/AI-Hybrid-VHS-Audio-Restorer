"""The tone-safe fresh floor (`same_percept.fresh_floor(..., tone_safe=True)`): a steady mains line survives, noise is
still redrawn, and a hiss reading still varies between seeds."""

import numpy as np
import pytest
import scipy.signal

from scripts import reward_noise_floor as nf
from scripts import same_percept

RATE = 44100
HUM_HZ = 50.0


def _hum_over_noise(seconds=8.0, amplitude=0.01, seed=3):
    t = np.arange(int(seconds * RATE)) / RATE
    noise = 0.01 * np.random.default_rng(seed).standard_normal(len(t))
    return noise + amplitude * np.sin(2 * np.pi * HUM_HZ * t), noise


def _stft(mono):
    return scipy.signal.stft(mono, RATE, nperseg=same_percept.STFT_FRAME, noverlap=same_percept.STFT_OVERLAP)[2]


def _coherence(mono, frequency=HUM_HZ):
    """|mean exp(i (dphi - 2 pi f hop / rate))| at the line's bin: 1 for a steady sine, about 0.5 for noise."""
    spectrum = _stft(np.asarray(mono, dtype=np.float64))
    row = spectrum[int(round(frequency * same_percept.STFT_FRAME / RATE))]
    hop = same_percept.STFT_FRAME - same_percept.STFT_OVERLAP
    advance = np.diff(np.angle(row)) - 2 * np.pi * frequency * hop / RATE
    return float(np.abs(np.mean(np.exp(1j * advance))))


def _band_db(mono, low, high):
    spectrum = np.abs(np.fft.rfft(mono)) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1.0 / RATE)
    return 10.0 * np.log10(np.sum(spectrum[(freqs >= low) & (freqs < high)]))


def test_the_old_redraw_turns_a_mains_line_to_noise():
    """The default (unchanged) redraw admits the line: its phase continuity falls to the noise value."""
    hum, _noise = _hum_over_noise()
    assert _coherence(hum) > 0.95
    assert _coherence(same_percept.fresh_floor(hum, RATE, 7)) < 0.7


def test_a_steady_sine_survives_the_tone_safe_redraw():
    """Phase continuity kept over 0.95 and the line's level within 0.5 dB."""
    hum, _noise = _hum_over_noise()
    fresh = same_percept.fresh_floor(hum, RATE, 7, tone_safe=True)
    assert _coherence(fresh) > 0.95
    assert _band_db(fresh, 48.0, 52.0) == pytest.approx(_band_db(hum, 48.0, 52.0), abs=0.5)


def test_the_tone_safe_redraw_still_redraws_the_noise():
    """Away from the line the floor is a new draw at its level: correlation under 0.15, level within 0.1 dB."""
    hum, _noise = _hum_over_noise()
    fresh = same_percept.fresh_floor(hum, RATE, 7, tone_safe=True)
    high = np.fft.irfft(np.fft.rfft(fresh) * (np.fft.rfftfreq(len(fresh), 1.0 / RATE) > 2000.0), len(fresh))
    base = np.fft.irfft(np.fft.rfft(hum) * (np.fft.rfftfreq(len(hum), 1.0 / RATE) > 2000.0), len(hum))
    assert abs(np.corrcoef(high, base)[0, 1]) < 0.15
    assert 10.0 * np.log10(np.mean(high**2) / np.mean(base**2)) == pytest.approx(0.0, abs=0.1)


def test_white_noise_is_almost_never_read_as_a_tone():
    """Under 1 % of a white noise's cells are tone cells, so a pure floor is redrawn as before."""
    noise = np.random.default_rng(1).standard_normal(4 * RATE)
    assert same_percept.tone_cells(_stft(noise)).mean() < 0.01


def test_a_hiss_reading_still_varies_between_seeds():
    """Two seeds give two draws: the 4-8 kHz level of each differs from the source's and from the other's."""
    hum, _noise = _hum_over_noise(seconds=4.0)
    audio = hum[:, np.newaxis]
    first = nf.fresh_floor_tone_a(audio, RATE, None)[:, 0]
    second = nf.fresh_floor_tone_b(audio, RATE, None)[:, 0]
    third = nf.fresh_floor_tone_c(audio, RATE, None)[:, 0]
    readings = {round(_band_db(x, 4000.0, 8000.0), 6) for x in (hum, first, second, third)}
    assert len(readings) == 4
    assert not np.array_equal(first, second)


def test_the_tone_safe_transforms_stay_out_of_the_hiss_set():
    """Opt-in: `--transforms hiss` keeps its eight transforms, so no tie band moves."""
    assert not any("tone" in name for name in nf.HISS_TRANSFORMS)
    assert {"fresh_floor_tone_a", "fresh_floor_tone_b", "fresh_floor_tone_c"} <= set(nf.TRANSFORMS)


def test_a_long_tone_safe_floor_is_redrawn_block_by_block():
    """65 s at 8 kHz: the blocked path keeps the length with `tone_safe`."""
    rate = 8000
    noise = 0.01 * np.random.default_rng(4).standard_normal(65 * rate)
    assert len(same_percept.fresh_floor(noise, rate, 9, tone_safe=True)) == len(noise)
