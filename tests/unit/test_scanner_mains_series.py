"""scanner_mains_vote 'series': a notch the head missed, added only where the hum stays in the quiet frames.

Gates (v151_v2_confirm/MISSED_HUM.md): the file louder than -90 dBFS, the family's whole-signal excess
6 dB or more, the same over the quietest 30% of frames, and the notched harmonic (fundamental, else the
second) 6 dB on its own there. Otherwise the vote is 'confirmed'. The default 'head' never reads it.
"""

from unittest.mock import patch

import numpy as np

from modules import config, filters, mains_vote

RATE = 44100
SECONDS = 12
LOG = "modules.mains_vote.log_msg"


def _time():
    """The sample times of a test signal."""
    return np.arange(SECONDS * RATE) / RATE


def _noise(scale=0.01, seed=3):
    """White noise."""
    return scale * np.random.default_rng(seed).standard_normal(SECONDS * RATE)


def _hum(mains_hz, harmonics=range(1, 9), scale=0.02):
    """A steady mains series, 1/k amplitudes."""
    t = _time()
    return sum((scale / k) * np.sin(2 * np.pi * mains_hz * k * t + k) for k in harmonics)


def _gated(signal):
    """`signal` in the first half of every second only: loud frames, then quiet ones."""
    return signal * ((_time() % 2.0) < 1.0)


def _series(signal, head_notch=0.0, line_rate_hz=0.0):
    """`series_notch`, the log silenced."""
    with patch(LOG):
        return mains_vote.series_notch(signal.astype(np.float32), RATE, head_notch, line_rate_hz)


def test_steady_hum_the_head_missed_gains_its_fundamental():
    """Hum under every frame: the series adds the 50 Hz notch with no head vote, against a 15734 line read."""
    assert _series(_hum(50.0) + _noise(), line_rate_hz=15734.0) == 50.0


def test_a_series_that_only_plays_in_the_loud_frames_adds_nothing():
    """A chord bed's partials (60 Hz family) gone in the quiet frames: no notch is added."""
    assert _series(_gated(_hum(60.0, scale=0.2)) + _noise()) == 0.0


def test_quiet_second_harmonic_only_gains_the_second_harmonic():
    """h1 absent, h2 and up steady: the notch goes on 2f."""
    assert _series(_hum(60.0, harmonics=range(2, 9)) + _noise()) == 120.0


def test_a_third_harmonic_only_series_adds_nothing():
    """h3+ only: the pair would remove nothing, so no notch is added."""
    assert _series(_hum(50.0, harmonics=range(3, 9)) + _noise()) == 0.0


def test_digital_silence_never_votes():
    """A file at or under -90 dBFS adds nothing, however clean its series reads."""
    assert mains_vote.series_added_notch((1e-6 * _hum(50.0)).astype(np.float32), RATE) == 0.0


def test_an_empty_signal_keeps_no_notch():
    """No samples: nothing is read."""
    assert mains_vote.series_added_notch(np.zeros(0, dtype=np.float32), RATE) == 0.0


def test_a_short_signal_falls_back_to_confirmed():
    """Too short for the quiet frames: the quiet gate fails and 'confirmed' decides on the head's vote."""
    signal = (_hum(50.0) + _noise())[: 3 * 16384 // 2]
    with patch.object(mains_vote, "confirmed_notch", return_value=7.0) as confirmed:
        assert _series(signal, head_notch=50.0) == 7.0
    confirmed.assert_called_once()


def test_noise_without_hum_drops_the_heads_chance_fire():
    """Hum-free noise: no family, so the head's fire goes as under 'confirmed'."""
    assert _series(_noise(0.1), head_notch=120.0) == 0.0


def test_series_is_reached_only_under_its_value():
    """'series' routes the scan's vote through series_notch; 'head' (the default) never calls it."""
    signal = (_hum(50.0) + _noise()).astype(np.float32)
    with patch.object(mains_vote, "series_notch", return_value=50.0) as series:
        head = filters._detect_mains_buzz_notch(signal, RATE, 15625.0)
        assert not series.called
        with patch("modules.filters.SCANNER_MAINS_VOTE", "series"):
            assert filters._detect_mains_buzz_notch(signal, RATE, 15625.0) == 50.0
    assert head == filters._head_mains_vote(signal, RATE, 15625.0)


def test_default_stays_head_and_series_is_accepted():
    """The default keeps every output's bytes; 'series' normalises to itself."""
    assert (config.CONFIG["scanner_mains_vote"], filters.SCANNER_MAINS_VOTE) == ("head", "head")
    assert config._normalize_scanner_mains_vote("series") == "series"
