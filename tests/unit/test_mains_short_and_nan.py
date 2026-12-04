"""Review fixes: a signal under two 4 s windows keeps the nominal notch; NaN frame levels give the empty reading."""

from unittest.mock import patch

import numpy as np

from modules import mains_spectra, mains_vote

RATE = 8000


def _hum(f0_hz, seconds):
    t = np.arange(int(seconds * RATE)) / RATE
    noise = 0.005 * np.random.default_rng(3).standard_normal(t.size)
    return (noise + 0.02 * np.sin(2 * np.pi * f0_hz * t)).astype(np.float32)


def test_fine_fundamental_under_two_windows_keeps_nominal():
    assert mains_vote.fine_fundamental_hz(_hum(50.21, 6), RATE, 50.21, 1) == 0.0


def test_short_signal_gets_no_off_grid_centre():
    with patch.object(mains_vote, "MAINS_NOTCH_CENTER", "measured"), patch("modules.mains_vote.log_msg"):
        assert mains_vote.notch_centre(_hum(50.21, 6), RATE, 50) == 0.0


def _nan_block(first, last):
    return np.full((last - first, 5), np.nan)


def test_quiet_frames_nan_levels_return_empty():
    frames = mains_spectra.quiet_frames(_nan_block, 4)
    assert frames.shape == (5, 0)


def test_quiet_mean_nan_levels_return_no_reading():
    mean = mains_spectra.quiet_mean(_nan_block, 4)
    assert mean.shape == (5,)
    assert np.isnan(mean).all()
