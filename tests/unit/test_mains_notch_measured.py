"""mains_notch_center: every ffmpeg mains notch on the nominal family ('nominal') or on the tape's own line ('measured').

Tape hum moves with playback speed; a nominal Q 15 notch cuts 52.12 Hz hum 2.2 dB (v151_v2_confirm/NOTCH_MEASURED.md).
'measured' centres the pre-conditioning pair, the surgical third-to-fifth harmonics and the post-denoise notch on
k * f0', the whole file's quiet-frame fit, and keeps the nominal centre where no line holds within 5%.
"""

from unittest.mock import patch

import numpy as np

from modules import auto_scanner, config, filters, mains_vote

RATE = 44100
SECONDS = 12


def _hum(f0_hz, harmonics=range(1, 5), scale=0.02):
    """A steady series on `f0_hz` over white noise."""
    t = np.arange(SECONDS * RATE) / RATE
    noise = 0.005 * np.random.default_rng(5).standard_normal(t.size)
    return (noise + sum((scale / k) * np.sin(2 * np.pi * f0_hz * k * t) for k in harmonics)).astype(np.float32)


def _centre(signal, notch, value="measured"):
    """`filters._mains_notch_centre` under `value`, the log silenced."""
    with patch.object(mains_vote, "MAINS_NOTCH_CENTER", value), patch("modules.mains_vote.log_msg"):
        return mains_vote.notch_centre(signal, RATE, notch)


def test_default_is_nominal_and_measured_is_accepted():
    """The default keeps every output's bytes; an unknown value falls back to it."""
    assert config.CONFIG["mains_notch_center"] == "nominal"
    assert config.MAINS_NOTCH_CENTER == "nominal"
    assert config._normalize_mains_notch_center("measured") == "measured"
    assert config._normalize_mains_notch_center("bogus") == "nominal"


def test_nominal_reads_nothing():
    """'nominal' never reads the signal: no centre, the vote's notch stands."""
    with patch.object(mains_vote, "measured_centre_hz") as reading:
        assert _centre(_hum(52.12), 50.0, "nominal") == 0.0
    reading.assert_not_called()


def test_speed_shifted_hum_is_centred_on_its_line():
    """52.12 Hz hum under a 50 Hz vote (or the 100 Hz harmonic's): f0' 52.12."""
    assert abs(_centre(_hum(52.12), 50.0) - 52.12) <= 0.05
    assert abs(_centre(_hum(52.12), 100.0) - 52.12) <= 0.05
    assert abs(_centre(_hum(58.68), 60.0) - 58.68) <= 0.05


def test_no_line_within_five_percent_keeps_the_nominal_notch():
    """Noise alone, or a line 8% off: the centre is refused."""
    assert _centre(_hum(50.0, harmonics=(), scale=0.0), 50.0) == 0.0
    assert _centre(_hum(54.0), 50.0) == 0.0


def test_no_vote_or_a_short_signal_reads_no_centre():
    """No notch placed, or too short a signal to read: 0.0."""
    assert _centre(_hum(52.12), 0.0) == 0.0
    assert mains_vote.measured_centre_hz(_hum(52.12)[:1000], RATE, 50.0) == 0.0
    assert mains_vote.measured_centre_hz(_hum(52.12), RATE, 0.0) == 0.0


def test_a_fit_that_leaves_the_family_is_refused():
    """A seed near the family whose refit wanders 5% off it keeps the nominal notch."""
    with patch.object(mains_vote, "speed_series", return_value=(53.0, {1: 53.0})):
        assert mains_vote.measured_centre_hz(_hum(51.0), RATE, 50.0) == 0.0


def test_without_a_centre_the_pre_conditioning_graph_is_nominal():
    """No centre: the graph is the nominal one, byte for byte."""
    nominal = filters._precondition_filter_from_config({"notch_hz": 50.0})
    assert "bandreject=f=50.0:width_type=q:w=15" in nominal
    assert filters._precondition_filter_from_config({"notch_hz": 50.0, "notch_centre_hz": 0.0}) == nominal


def test_the_pre_conditioning_pair_takes_the_centre():
    """With a centre the Q 15 pair sits on f0' and 2 f0'."""
    centred = filters._precondition_filter_from_config({"notch_hz": 100.0, "notch_centre_hz": 52.12})
    assert "bandreject=f=52.12:width_type=q:w=15" in centred
    assert "bandreject=f=104.24:width_type=q:w=15" in centred
    assert "f=50.0" not in centred
    assert filters._precondition_filter_from_config({"notch_hz": 0.0, "notch_centre_hz": 52.12}) == (
        filters._precondition_filter_from_config({"notch_hz": 0.0})
    )


def test_the_surgical_and_post_denoise_notches_take_the_centre():
    """The third-to-fifth harmonics and the Q 40 fundamental on k * f0'."""
    strategy = {"precondition_filters": {"notch_hz": 50.0, "notch_centre_hz": 52.12}}
    assert filters.build_pre_denoise_surgical_filter(strategy) == ",".join(
        f"bandreject=f={f}:width_type=q:w=30" for f in (156.36, 208.48, 260.6)
    )
    assert filters.build_post_denoise_cleanup_filter(strategy) == "bandreject=f=52.12:width_type=q:w=40"
    nominal = {"precondition_filters": {"notch_hz": 50.0}}
    assert filters.build_post_denoise_cleanup_filter(nominal) == "bandreject=f=50.0:width_type=q:w=40"


def test_the_report_carries_the_centre_only_when_measured():
    """The profile gains `notch_centre_hz` only with a centre: the default report keeps its keys."""
    assert auto_scanner._notch_centre_entry({}) == {}
    assert auto_scanner._notch_centre_entry({"notch_centre_hz": 0.0}) == {}
    assert auto_scanner._notch_centre_entry({"notch_centre_hz": 52.12}) == {"notch_centre_hz": 52.12}


def test_the_scan_reports_the_centre_it_read():
    """`_extract_profile_from_signal` and the strategy carry a centre the scan read, and none it did not."""
    signal = _hum(52.12)
    with patch.object(auto_scanner, "notch_centre", return_value=0.0):
        assert "notch_centre_hz" not in auto_scanner._extract_profile_from_signal(signal, RATE)
    with patch.object(auto_scanner, "notch_centre", return_value=52.12):
        profile = auto_scanner._extract_profile_from_signal(signal, RATE)
    assert profile["notch_centre_hz"] == 52.12
    assert auto_scanner.evaluate_restoration_strategy(profile)["precondition_filters"]["notch_centre_hz"] == 52.12


def test_centred_notch_keeps_the_vote_without_a_centre():
    """The vote's own notch with no centre or no notch."""
    assert filters._centred_notch(100.0, 0.0) == 100.0
    assert filters._centred_notch(0.0, 52.12) == 0.0
    assert filters._centred_notch(50.0, 52.12) == 52.12


def test_auto_ffmpeg_native_takes_the_centre():
    """The auto_ffmpeg_native profile notches the measured fundamental."""
    with patch("modules.mains_vote.notch_centre", return_value=52.12), patch.object(filters, "_detect_mains_buzz_notch", return_value=50.0):
        with patch.object(filters, "_read_stereo_audio_for_analysis", return_value=(np.stack([_hum(52.12)] * 2, axis=1), RATE)):
            assert filters._analyze_vhs_audio_profile("x.wav")["notch"] == 52.12
