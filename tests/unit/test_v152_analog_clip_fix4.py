"""`declip_verdict: analog`, review fix 4: a doubt band under `RATIO` and the coder search reaching LAME's 32 kHz cut."""

import numpy as np
from scipy import signal as sps

from modules import analog_clip

RATE = 48000


def _programme(seed=2, seconds=12, rate=RATE):
    rng = np.random.default_rng(seed)
    count = rate * seconds
    values = sps.lfilter(*sps.butter(1, 3000 / (rate / 2)), rng.standard_normal(count))
    values *= np.repeat(np.abs(rng.standard_normal(count // 2400 + 1)) + 0.2, 2400)[:count]
    return 0.5 * values / np.max(np.abs(values))


def _noisy(values, dbfs=-90, seed=9):
    return values + np.random.default_rng(seed).standard_normal(len(values)) * 10 ** (dbfs / 20)


def test_a_clip_behind_a_20k_brickwall_reads_none_not_false():
    clipped = np.clip(_programme(), -0.25, 0.25)
    brickwalled = _noisy(sps.lfilter(sps.firwin(1001, 20000, fs=RATE), 1, clipped))
    reads = analog_clip.channel_reads(brickwalled, RATE)
    assert analog_clip.DOUBT <= max(reads) < analog_clip.RATIO
    assert not analog_clip.coder_lowpass(brickwalled, RATE)
    assert analog_clip.analog_clipped(brickwalled, RATE) is None


def test_the_doubt_band_sits_under_ratio_and_over_the_controls():
    assert analog_clip.DOUBT > 1.57
    assert analog_clip.DOUBT < analog_clip.RATIO


def test_a_best_read_in_the_band_gives_none():
    assert analog_clip._verdict([analog_clip.DOUBT, 0.5]) is None
    assert analog_clip._verdict([analog_clip.DOUBT - 0.01, 0.5]) is False
    assert analog_clip._verdict([analog_clip.RATIO, None]) is True
    assert analog_clip._verdict([None, 1.9]) is None


def test_controls_in_the_band_are_counted():
    reads = [[1.2, 0.9], [1.7, 1.1], [1.99, None], [0.8, 1.64], [2.5, 1.0]]
    assert sum(analog_clip._in_doubt(read) for read in reads) == 2
    assert not analog_clip._in_doubt([None, None])


def test_clean_programme_stays_false():
    assert analog_clip.analog_clipped(_noisy(_programme()), RATE) is False


def _emptied_over(values, rate, cut_hz):
    spectrum = np.fft.rfft(values)
    spectrum[np.fft.rfftfreq(len(values), 1.0 / rate) > cut_hz] = 0
    return np.fft.irfft(spectrum, len(values))


def test_a_coder_cut_0_7_khz_under_nyquist_at_32k_is_found():
    rate = 32000
    coded = _emptied_over(_programme(rate=rate, seconds=4), rate, 15300)
    drop, centre = analog_clip.cliff(coded, rate)
    assert centre > rate / 2 - 1300
    assert drop >= analog_clip.CODED_CLIFF_DB
    assert analog_clip.coder_lowpass(coded, rate)
