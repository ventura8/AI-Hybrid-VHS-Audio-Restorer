"""scanner_mains_vote 'audible': a mains harmonic is notched only where the listener hears its line.

The file's loud frames play at ear v4's critical level; a 50 / 60 Hz family's h1 or h2 is notched where its line,
as a median over the quietest 30% of 2 s stretches, clears ISO 226 at its own frequency
(v151_v2_confirm/HUM_AUDIBLE_VOTE.md). The default 'head' never reads it.
"""

from unittest.mock import patch

import numpy as np
import pytest

from modules import config, filters, mains_audible

RATE = 44100
SECONDS = 20
LOG = "modules.mains_audible.log_msg"
LEVEL = "modules.ear.hiss_floor.L_CRIT_DB"


def _time():
    """The sample times of a test signal."""
    return np.arange(SECONDS * RATE) / RATE


def _programme():
    """A loud 440 Hz tone in the first half of every 4 s, over quiet white noise: loud and quiet stretches."""
    t = _time()
    return 0.3 * np.sin(2 * np.pi * 440.0 * t) * ((t % 4.0) < 2.0) + 0.003 * np.random.default_rng(5).standard_normal(t.size)


def _hum(mains_hz, scale, harmonics=(1, 2)):
    """A steady mains series, 1/k amplitudes."""
    t = _time()
    return sum((scale / k) * np.sin(2 * np.pi * mains_hz * k * t + k) for k in harmonics)


def _vote(signal, head_notch=0.0, centre="nominal"):
    """`audible_notch` at 86.8 dB SPL, the log silenced."""
    with patch(LOG), patch(LEVEL, 86.8), patch.object(mains_audible, "MAINS_NOTCH_CENTER", centre):
        return mains_audible.audible_notch(np.asarray(signal, dtype=np.float32), RATE, head_notch)


def test_audible_hum_is_notched_at_its_fundamental():
    """A 50 Hz line well over ISO 226 in the quiet stretches: the 50 Hz notch, with no head vote."""
    assert _vote(_programme() + _hum(50.0, 0.01)) == 50.0


def test_an_inaudible_line_drops_the_heads_notch():
    """The line stands over its ring but under the threshold of hearing: no notch, whatever the head voted."""
    assert _vote(_programme() + _hum(50.0, 0.0003), head_notch=50.0) == 0.0


def test_second_harmonic_only_is_notched_on_the_second_harmonic():
    """h1 absent, h2 audible: the notch goes on 2f."""
    assert _vote(_programme() + _hum(60.0, 0.01, harmonics=(2,))) == 120.0


def test_noise_alone_reads_no_line():
    """Loud low-frequency noise and no line: no stretch holds a line, so no notch."""
    noise = 0.05 * np.random.default_rng(9).standard_normal(SECONDS * RATE)
    assert _vote(_programme() + noise, head_notch=60.0) == 0.0


def test_a_line_only_in_the_loud_stretches_is_not_notched():
    """A bass partial under the programme alone: the quiet stretches hold no line."""
    t = _time()
    assert _vote(_programme() + _hum(50.0, 0.05) * ((t % 4.0) < 2.0)) == 0.0


def test_digital_silence_and_a_short_signal_never_vote():
    """At or under -90 dBFS: no notch; shorter than one 2 s stretch: the head's vote (none here)."""
    assert _vote(np.zeros(SECONDS * RATE), head_notch=50.0) == 0.0
    assert _vote(_hum(50.0, 0.1)[:RATE]) == 0.0
    assert not mains_audible.family_margins(np.zeros(0), RATE)


def test_speed_shifted_hum_is_read_at_the_measured_centre():
    """52.4 Hz hum (4.8% off): nominal 50 +-0.5% misses it; `mains_notch_center: measured` reads it at f0' and notches 50."""
    signal = _programme() + _hum(52.4, 0.01)
    assert _vote(signal) == 0.0
    assert _vote(signal, centre="measured") == 50.0


def test_the_measured_centre_falls_back_to_nominal_without_a_line():
    """No line within 5%: the measured reading is the nominal one."""
    signal = _programme() + _hum(50.0, 0.01)
    with patch(LEVEL, 86.8):
        nominal = mains_audible.family_margins(signal, RATE)
        with patch.object(mains_audible, "MAINS_NOTCH_CENTER", "measured"):
            assert mains_audible.family_margins(signal, RATE)[(60.0, 1)] == nominal[(60.0, 1)]


def test_the_playback_level_moves_the_verdict():
    """The same line clears ISO 226 at the calibrated listener's 86.8 dB SPL and not at 66.8."""
    signal = (_programme() + _hum(50.0, 0.003)).astype(np.float32)
    with patch(LEVEL, 86.8):
        loud = mains_audible.family_margins(signal, RATE)[(50.0, 1)]
    with patch(LEVEL, 66.8):
        soft = mains_audible.family_margins(signal, RATE)[(50.0, 1)]
    assert loud == pytest.approx(soft + 20.0, abs=0.01)


def test_iso226_reads_the_standard_and_interpolates_on_log_frequency():
    """44.0 dB SPL at 50 Hz, 26.5 at 100, between 37.5 and 44.0 at 56 Hz, clamped past the table."""
    assert mains_audible.iso226_threshold_db(50.0) == pytest.approx(44.0)
    assert mains_audible.iso226_threshold_db(100.0) == pytest.approx(26.5)
    assert 37.5 < mains_audible.iso226_threshold_db(56.0) < 44.0
    assert mains_audible.iso226_threshold_db(10.0) == pytest.approx(78.5)


def test_notch_from_margins_takes_the_best_family_and_the_margin():
    """The best audible line's family, h1 when it clears, else h2; nothing under the margin."""
    margins = {(50.0, 1): -3.0, (50.0, 2): 2.0, (60.0, 1): 1.0, (60.0, 2): -9.0}
    assert mains_audible.notch_from_margins(margins) == 100.0
    assert mains_audible.notch_from_margins({**margins, (60.0, 2): 4.0}) == 60.0
    assert mains_audible.notch_from_margins(margins, margin_db=3.0) == 0.0
    assert mains_audible.notch_from_margins({}) == 0.0


def test_pal_line_rate_never_votes_60():
    """An audible 60 Hz line on a tape whose line rate reads PAL: only the 50 Hz family is read, so no notch."""
    signal = np.asarray(_programme() + _hum(60.0, 0.01), dtype=np.float32)
    with patch(LOG), patch(LEVEL, 86.8):
        assert mains_audible.audible_notch(signal, RATE, 0.0) == 60.0
        assert mains_audible.audible_notch(signal, RATE, 0.0, 15625.0) == 0.0
        assert set(mains_audible.family_margins(signal, RATE, 15625.0)) == {(50.0, 1), (50.0, 2)}
        assert set(mains_audible.family_margins(signal, RATE, 15734.0)) == {(60.0, 1), (60.0, 2)}


def test_a_changed_vote_is_logged():
    """The vote that differs from the head's is logged with each line's margin; an equal one is not."""
    signal = (_programme() + _hum(50.0, 0.01)).astype(np.float32)
    with patch(LOG) as log, patch(LEVEL, 86.8):
        mains_audible.audible_notch(signal, RATE, 120.0)
        mains_audible.audible_notch(signal, RATE, 50.0)
    assert log.call_count == 1
    assert "audible reading notches 50 Hz" in log.call_args.args[0]


def test_audible_is_reached_only_under_its_value():
    """'audible' routes the scan's vote through audible_notch; 'head' (the default) never calls it."""
    signal = (_programme() + _hum(50.0, 0.01)).astype(np.float32)
    with patch.object(mains_audible, "audible_notch", return_value=100.0) as audible:
        head = filters._detect_mains_buzz_notch(signal, RATE, 15625.0)
        assert not audible.called
        with patch("modules.filters.SCANNER_MAINS_VOTE", "audible"):
            assert filters._detect_mains_buzz_notch(signal, RATE, 15625.0) == 100.0
        assert audible.call_args.args[3] == 15625.0
    assert head == filters._head_mains_vote(signal, RATE, 15625.0)


def test_default_stays_head_and_audible_is_accepted():
    """The default keeps every output's bytes; 'audible' normalises to itself."""
    assert (config.CONFIG["scanner_mains_vote"], filters.SCANNER_MAINS_VOTE) == ("head", "head")
    assert config._normalize_scanner_mains_vote("audible") == "audible"


@pytest.mark.parametrize("rate", [44100, 48000])
@pytest.mark.parametrize("head", [0.0, 50.0, 120.0])
def test_a_group_under_one_stretch_keeps_the_heads_vote(rate, head):
    """Under 2 s no line is read: the head's vote stands (silent or not); from 2 s the reading decides."""
    t = np.arange(int(1.9 * rate)) / rate
    short = (0.05 * np.sin(2 * np.pi * 50.0 * t)).astype(np.float32)
    with patch(LOG), patch(LEVEL, 86.8):
        assert mains_audible.audible_notch(short, rate, head) == head
        assert mains_audible.audible_notch(np.zeros(rate, dtype=np.float32), rate, head) == head
    assert mains_audible.too_short(short, rate)
    assert not mains_audible.too_short(np.zeros(2 * rate), rate)


@pytest.mark.parametrize("rate", [44100, 48000])
def test_60_hz_hum_on_its_second_harmonic_alone_is_notched_at_120(rate):
    """60 Hz hum carried only by its 120 Hz line votes 120, at either rate."""
    t = np.arange(SECONDS * rate) / rate
    programme = 0.3 * np.sin(2 * np.pi * 440.0 * t) * ((t % 4.0) < 2.0) + 0.003 * np.random.default_rng(5).standard_normal(t.size)
    hum = 0.01 * np.sin(2 * np.pi * 120.0 * t)
    with patch(LOG), patch(LEVEL, 86.8):
        assert mains_audible.audible_notch((programme + hum).astype(np.float32), rate, 0.0) == 120.0


def test_48_khz_reads_like_44_1():
    """50 Hz hum at 48 kHz is notched at its fundamental, as at 44.1."""
    t = np.arange(SECONDS * 48000) / 48000
    programme = 0.3 * np.sin(2 * np.pi * 440.0 * t) * ((t % 4.0) < 2.0) + 0.003 * np.random.default_rng(5).standard_normal(t.size)
    hum = sum((0.01 / k) * np.sin(2 * np.pi * 50.0 * k * t + k) for k in (1, 2))
    with patch(LOG), patch(LEVEL, 86.8):
        assert mains_audible.audible_notch((programme + hum).astype(np.float32), 48000, 0.0) == 50.0
