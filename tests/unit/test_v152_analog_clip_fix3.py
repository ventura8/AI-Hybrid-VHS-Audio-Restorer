"""`declip_verdict: analog`, review fix 3: a slowly moving DC and a converter's brickwall near Nyquist."""

import numpy as np
from scipy import signal as sps

from modules import analog_clip

RATE = 48000


def _programme(seed=4, seconds=12):
    rng = np.random.default_rng(seed)
    count = RATE * seconds
    values = sps.lfilter(*sps.butter(1, 3000 / (RATE / 2)), rng.standard_normal(count))
    values *= np.repeat(np.abs(rng.standard_normal(count // 2400 + 1)) + 0.2, 2400)[:count]
    return 0.5 * values / np.max(np.abs(values))


def _noisy(values, dbfs=-90, seed=9):
    return values + np.random.default_rng(seed).standard_normal(len(values)) * 10 ** (dbfs / 20)


def _drift(count, level=0.1):
    return level * np.sin(2 * np.pi * 0.2 * np.arange(count) / RATE)


def test_a_clip_under_a_slow_drift_is_detected():
    clipped = np.clip(_programme(), -0.25, 0.25)
    assert analog_clipped_with(clipped + _drift(len(clipped))) is True
    assert min(analog_clip.channel_reads(clipped + _drift(len(clipped)), RATE)) >= analog_clip.RATIO


def analog_clipped_with(values):
    return analog_clip.analog_clipped(values, RATE)


def test_a_slow_drift_makes_no_rail_on_clean_programme():
    clean = _programme()
    assert analog_clipped_with(clean + _drift(len(clean))) is False


def test_slow_dc_follows_a_drift_and_reads_none_under_three_frames():
    frame = analog_clip.frame_length(RATE)
    drift = _drift(RATE * 10)
    dc = analog_clip.slow_dc(drift, frame)
    centres = (np.arange(len(dc)) + 0.5) * frame
    inner = slice(analog_clip.DC_FRAMES, -analog_clip.DC_FRAMES)
    assert np.max(np.abs(dc - np.interp(centres, np.arange(len(drift)), drift))[inner]) < 0.005
    assert analog_clip.slow_dc(np.zeros(2 * frame), frame) is None
    assert analog_clip.kept_frames(np.zeros(2 * frame), frame, None) is None


def test_dc_rows_interpolate_between_frame_centres():
    rows = analog_clip.dc_rows(np.array([0.0, 1.0, 2.0]), 4, 0, 3)
    assert rows.shape == (3, 4)
    assert rows[1].tolist() == [0.625, 0.875, 1.125, 1.375]


def test_an_analog_brickwall_at_48k_reads_false_not_none():
    brickwalled = _noisy(sps.lfilter(sps.firwin(1001, 20000, fs=RATE), 1, _programme()))
    drop, centre = analog_clip.cliff(brickwalled, RATE)
    assert drop >= analog_clip.CODED_CLIFF_DB
    assert centre >= analog_clip.CODER_TOP_HZ
    assert not analog_clip.coder_lowpass(brickwalled, RATE)
    assert analog_clipped_with(brickwalled) is False


def _coded(values, cutoff):
    spectrum = np.fft.rfft(values)
    spectrum[np.fft.rfftfreq(len(values), 1 / RATE) > cutoff] = 0
    return np.fft.irfft(spectrum, len(values))


def test_a_coder_low_pass_still_falls_back():
    clean = _noisy(_programme() / 3, -70)
    assert analog_clip.coder_lowpass(_coded(clean, 16000), RATE)
    assert analog_clip.coder_lowpass(_coded(clean, 20500), RATE)
    assert analog_clipped_with(_coded(clean, 16000)) is None


def test_an_upsample_is_not_a_coder():
    clean = _noisy(_programme() / 3, -90)
    upsampled = sps.resample_poly(clean, 2, 1)
    assert not analog_clip.coder_lowpass(upsampled, 2 * RATE)
    assert analog_clip.cliff(np.zeros(100), RATE) == (0.0, 0.0)


def test_a_still_dc_stays_one_mean_so_a_quantiser_keeps_its_grid():
    frame = analog_clip.frame_length(RATE)
    steady = np.round(_programme() * 127) / 127 + 0.1
    dc = analog_clip.slow_dc(steady, frame)
    assert np.ptp(dc) == 0.0
    assert dc[0] == analog_clip.dc_offset(steady)
