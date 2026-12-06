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


def _intermittent(signal, on_share=0.25, chunk_s=0.75):
    """`signal` in the first `on_share` of every `chunk_s` chunk: a bed's notes starting and stopping."""
    return signal * ((_time() % chunk_s) < on_share * chunk_s)


def test_quiet_frame_prominence_reads_steady_hum_high_and_a_stopping_bed_low():
    """Steady hum stands in every quiet frame; a series present in a quarter of them reads a low median."""
    steady = mains_vote.quiet_frame_prominence_db(_hum(50.0) + _noise(), RATE, 50.0)
    stopping = mains_vote.quiet_frame_prominence_db(_intermittent(_hum(50.0, scale=0.2)) + _noise(), RATE, 50.0)
    assert steady >= mains_vote.SERIES_MIN_FRAME_PROMINENCE_DB > stopping


def test_quiet_frame_prominence_of_a_short_signal_is_zero():
    """Too short for two frames: 0 dB, so the gate refuses."""
    assert mains_vote.quiet_frame_prominence_db(_noise()[:1000], RATE, 50.0) == 0.0


def test_a_series_under_the_frame_prominence_adds_nothing():
    """Every averaged gate passes, the per-frame median does not: no notch is added."""
    with patch("modules.mains_vote.quiet_frame_prominence_db", return_value=1.0), patch(LOG):
        assert mains_vote.series_added_notch((_hum(50.0) + _noise()).astype(np.float32), RATE) == 0.0


def test_the_frame_gate_sits_in_the_robust_band():
    """4.5 dB: a line at 4.6 (IA 018 reads 4.33-5.25 under same-percept transforms) is notched, not refused."""
    assert mains_vote.SERIES_MIN_FRAME_PROMINENCE_DB == 4.5
    with patch("modules.mains_vote.quiet_frame_prominence_db", return_value=4.6), patch(LOG):
        assert mains_vote.series_added_notch((_hum(50.0) + _noise()).astype(np.float32), RATE) == 50.0


def _tone(freq_hz, scale=0.05):
    """A steady sine at `freq_hz` in every frame."""
    return scale * np.sin(2 * np.pi * freq_hz * _time())


def test_the_line_gate_is_off_by_default():
    """Off: a 98 Hz partial over a 50 Hz family still reads as 100 Hz hum (tape hum drifts off the grid)."""
    assert mains_vote.SERIES_LINE_TOLERANCE_HZ == 0.0
    assert _series(_tone(98.0) + _hum(50.0, harmonics=range(3, 9)) + _noise()) == 100.0


@patch.object(mains_vote, "SERIES_LINE_TOLERANCE_HZ", 0.5)
def test_steady_partials_near_a_mains_line_add_nothing():
    """Music partials at 98, 110 and 55 Hz (a series that reads as 50 Hz family) are off the line: no notch."""
    for partial in (98.0, 110.0, 55.0):
        signal = _tone(partial) + _hum(50.0, harmonics=range(3, 9), scale=0.02) + _noise()
        assert _series(signal) == 0.0, partial


@patch.object(mains_vote, "SERIES_LINE_TOLERANCE_HZ", 0.5)
def test_hum_on_or_near_its_line_is_kept():
    """Hum at 50.0, 49.8 (grid drift) and 60.1 Hz keeps its notch."""
    assert _series(_hum(50.0) + _noise()) == 50.0
    assert _series(_hum(49.8) + _noise()) == 50.0
    assert _series(_hum(60.1) + _noise()) == 60.0


def test_line_frequency_is_read_to_a_fraction_of_a_bin():
    """The quadratic fit reads a 99.3 Hz line within 0.2 Hz on a 2.69 Hz grid."""
    freqs, psd = mains_vote.spectral_denoise.quiet_psd(_tone(99.3) + _noise(0.001), RATE)
    assert abs(mains_vote.line_frequency_hz(freqs, psd, 100.0) - 99.3) < 0.2


def test_a_flat_spectrum_reads_its_strongest_bin():
    """No curvature (a flat top) keeps the bin centre."""
    freqs = np.arange(64) * 2.0
    assert mains_vote.line_frequency_hz(freqs, np.ones(64), 50.0) == freqs[21]


def test_the_speed_gate_is_off_by_default():
    """Off: 52 Hz speed-shifted hum still notches at the nominal 50 Hz (every output keeps its bytes)."""
    assert mains_vote.SERIES_SPEED_MIN_HARMONICS == 0
    assert _series(_hum(50.0) + _noise()) == 50.0


@patch.object(mains_vote, "SERIES_SPEED_MIN_HARMONICS", 3)
def test_speed_shifted_hum_is_notched_on_its_own_fundamental():
    """Hum played 4% fast (52.1 Hz) and 2% slow (58.7 Hz) keeps its notch, placed on the fitted fundamental."""
    assert abs(_series(_hum(52.12) + _noise()) - 52.12) < 0.1
    assert abs(_series(_hum(58.7) + _noise()) - 58.7) < 0.1
    assert abs(_series(_hum(50.0, harmonics=range(2, 9)) + _noise()) - 50.0) < 0.1


@patch.object(mains_vote, "SERIES_SPEED_MIN_HARMONICS", 3)
def test_a_lone_partial_near_a_mains_line_adds_nothing():
    """A held 98 Hz partial over a few stray lines is no harmonic series of one fundamental: no notch."""
    assert _series(_tone(98.0, scale=0.2) + _noise()) == 0.0


@patch.object(mains_vote, "SERIES_SPEED_MIN_HARMONICS", 3)
def test_a_series_of_the_other_family_adds_nothing():
    """A series fitted at 56 Hz (60 Hz side of the split) does not stand for a 50 Hz notch."""
    with patch.object(mains_vote, "speed_series_reading", return_value=(56.0, {1: 56.0}, [1, 2, 3])):
        assert mains_vote.speed_series_notch(_noise(), RATE, 50.0) == 0.0
    with patch.object(mains_vote, "speed_series_reading", return_value=(51.0, {1: 51.0}, [1, 2, 3])):
        assert mains_vote.speed_series_notch(_noise(), RATE, 100.0) == 51.0


def test_speed_series_reads_the_common_fundamental():
    """Lines at k * 52.12 with one stray line fit f0' = 52.12 and match only the harmonics."""
    lines = np.array([52.1, 104.3, 156.3, 171.0, 208.5])
    f0_hz, matched = mains_vote.speed_series(lines, 52.0)
    assert abs(f0_hz - 52.12) < 0.05
    assert sorted(matched) == [1, 2, 3, 4]


def test_speed_series_outside_the_range_or_without_lines_reads_none():
    """A seed outside 45-66 Hz, a refit that leaves it, or no lines at all read (0.0, {})."""
    assert mains_vote.speed_series(np.array([40.0, 80.0]), 40.0) == (0.0, {})
    assert mains_vote.speed_series(np.array([]), 50.0) == (0.0, {})
    assert mains_vote.speed_series(np.array([132.5]), 65.9) == (0.0, {})
    assert mains_vote.speed_series(np.array([310.0]), 50.0) == (50.0, {})


def test_speed_series_reading_of_a_short_signal_is_empty():
    """Too short for the quiet frames: nothing read."""
    assert mains_vote.speed_series_reading(_noise()[:1000], RATE, 50.0) == (0.0, {}, [])
