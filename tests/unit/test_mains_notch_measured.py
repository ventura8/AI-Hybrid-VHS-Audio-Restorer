"""mains_notch_center: every ffmpeg mains notch on the nominal family ('nominal') or on the tape's own line ('measured').

Tape hum moves with playback speed; a nominal Q 15 notch cuts 52.12 Hz hum 2.2 dB (v151_v2_confirm/NOTCH_MEASURED.md).
'measured' centres the pre-conditioning pair, the surgical third-to-fifth harmonics and the post-denoise notch on
k * f0', the whole file's quiet-frame fit, and keeps the nominal centre where no line holds within 5%.
"""

from unittest.mock import patch

import numpy as np

from modules import auto_scanner, config, filters, mains_centre, mains_vote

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


def test_separate_on_grid_second_harmonic_keeps_the_nominal_pair():
    """A stronger line at 104.24 Hz must not displace a separate 100 Hz line."""
    t = np.arange(SECONDS * RATE) / RATE
    signal = 0.05 * np.sin(2 * np.pi * 104.24 * t) + 0.01 * np.sin(2 * np.pi * 100 * t)
    with patch.object(mains_vote, "MAINS_NOTCH_CENTER", "measured"), patch("modules.mains_vote.log_msg"):
        entry = mains_vote.centre_entry(signal, RATE, 100.0)
    assert abs(entry["notch_centre_hz"] - 52.12) <= 0.05
    assert entry.get("notch_keep_nominal")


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
    with patch.object(auto_scanner, "centre_entry", return_value={}):
        assert "notch_centre_hz" not in auto_scanner._extract_profile_from_signal(signal, RATE)
    with patch.object(auto_scanner, "centre_entry", return_value={"notch_centre_hz": 52.12}):
        profile = auto_scanner._extract_profile_from_signal(signal, RATE)
    assert profile["notch_centre_hz"] == 52.12
    assert auto_scanner.evaluate_restoration_strategy(profile)["precondition_filters"]["notch_centre_hz"] == 52.12


def test_centred_notch_keeps_the_vote_without_a_centre():
    """The vote's own notch with no centre or no notch."""
    assert mains_centre.centred_notch(100.0, 0.0) == 100.0
    assert mains_centre.centred_notch(0.0, 52.12) == 0.0
    assert mains_centre.centred_notch(50.0, 52.12) == 52.12


def test_auto_ffmpeg_native_takes_the_centre():
    """The auto_ffmpeg_native profile notches the measured fundamental."""
    with patch("modules.mains_vote.notch_centre", return_value=52.12), patch.object(filters, "_detect_mains_buzz_notch", return_value=50.0):
        with patch.object(filters, "_read_stereo_audio_for_analysis", return_value=(np.stack([_hum(52.12)] * 2, axis=1), RATE)):
            assert filters._analyze_vhs_audio_profile("x.wav")["notch"] == 52.12


def _with_grid_line(f0_hz, scale=0.005):
    """`_hum(f0_hz)` plus an on-grid 50 Hz line of its own (IA 136, 126, 207)."""
    t = np.arange(SECONDS * RATE) / RATE
    return (_hum(f0_hz) + scale * np.sin(2 * np.pi * 50.0 * t)).astype(np.float32)


def _entry(signal, notch, value="measured"):
    with patch.object(mains_vote, "MAINS_NOTCH_CENTER", value), patch("modules.mains_vote.log_msg"):
        return mains_vote.centre_entry(signal, RATE, notch)


def test_an_on_grid_line_beside_the_centre_keeps_the_nominal_notches():
    """52.12 Hz hum with a 50 Hz line of its own: both are notched; without it, the centre alone."""
    both, alone = _entry(_with_grid_line(52.12), 50.0), _entry(_hum(52.12), 50.0)
    assert both["notch_keep_nominal"]
    assert abs(both["notch_centre_hz"] - 52.12) <= 0.1
    assert (list(alone), (abs(alone["notch_centre_hz"] - 52.12) <= 0.05), _entry(_hum(52.12), 50.0, "nominal")) == (
        ["notch_centre_hz"],
        True,
        {},
    )
    assert _entry(_hum(50.0, harmonics=(), scale=0.0), 50.0) == {}


def test_a_centre_on_the_grid_line_is_one_line():
    """f0' within 0.5 Hz of the family, or no centre, or a signal under two 4 s windows: no second pair."""
    assert not mains_vote.nominal_line_holds(_hum(50.2), RATE, 50.0, 50.2)
    assert not mains_vote.nominal_line_holds(_hum(52.12), RATE, 50.0, 0.0)
    assert not mains_vote.nominal_line_holds(_hum(52.12)[: 6 * RATE], RATE, 50.0, 52.12)


def test_every_graph_keeps_the_nominal_notches_beside_the_centre():
    """`notch_keep_nominal`: the pair, the surgical harmonics and the post-denoise notch on both fundamentals."""
    both = {"notch_hz": 100.0, "notch_centre_hz": 52.12, "notch_keep_nominal": True}
    graph = filters._precondition_filter_from_config(both)
    assert all(f"bandreject={line}width_type=q:w=15" in graph for line in ("f=52.12:", "f=104.24:", "f=50.0:", "f=100.0:"))


def test_the_surgical_and_post_notches_keep_the_nominal_beside_the_centre():
    both = {"notch_hz": 100.0, "notch_centre_hz": 52.12, "notch_keep_nominal": True}
    strategy = {"precondition_filters": both}
    assert filters.build_pre_denoise_surgical_filter(strategy).endswith(
        ",".join(f"bandreject=f={f}:width_type=q:w=30" for f in (150.0, 200.0, 250.0))
    )
    assert filters.build_post_denoise_cleanup_filter(strategy) == "bandreject=f=52.12:width_type=q:w=40,bandreject=f=50.0:width_type=q:w=40"
    assert mains_centre.kept_nominal(50.0, 0.0, True) == 0.0
    assert auto_scanner._notch_centre_entry(both) == {"notch_centre_hz": 52.12, "notch_keep_nominal": True}


def test_auto_ffmpeg_native_keeps_the_nominal_pair_beside_the_centre():
    entry = {"notch_centre_hz": 52.12, "notch_keep_nominal": True}
    with patch("modules.mains_vote.centre_entry", return_value=entry), patch.object(filters, "_detect_mains_buzz_notch", return_value=50.0):
        with patch.object(filters, "_read_stereo_audio_for_analysis", return_value=(np.stack([_hum(52.12)] * 2, axis=1), RATE)):
            profile = filters._analyze_vhs_audio_profile("x.wav")
    assert profile["notch"] == 52.12
    assert profile["notch_extra"] == 50.0
    graph = filters._build_vhs_native_filter_string(notch_freq=52.12, extra_notch_freq=50.0)
    assert "bandreject=f=52.12:width_type=q:w=15" in graph
    assert "bandreject=f=50.0:width_type=q:w=15" in graph


def _on_grid_with_neighbours():
    """A 50.00 Hz series with partials 1.4-1.9 Hz beside h1 and h2 that pull the scan's 2.7 Hz fit off the grid."""
    t = np.arange(SECONDS * RATE) / RATE
    neighbours = 0.008 * (np.sin(2 * np.pi * 51.4 * t) + np.sin(2 * np.pi * 101.9 * t))
    return (_hum(50.0) + neighbours).astype(np.float32)


def test_snap_half_width_is_the_q15_notch_at_minus_20_db():
    """Q15's -20 dB notch reaches 0.167 Hz either side of 50 Hz and 0.201 of 60."""
    assert abs(mains_vote.snap_half_width_hz(50.0) - 0.167) <= 0.002
    assert abs(mains_vote.snap_half_width_hz(60.0) - 0.201) <= 0.002


def test_on_grid_line_with_neighbour_partials_keeps_nominal():
    """The fine reading finds 50.00 under the coarse fit: the nominal notch stays (no centre)."""
    assert _centre(_on_grid_with_neighbours(), 50.0) == 0.0
    assert _centre(_hum(50.0), 100.0) == 0.0


def test_shifted_line_reads_fine_centre():
    """52.12 Hz hum still centres, read on the fine bins."""
    assert abs(_centre(_hum(52.12), 50.0) - 52.12) <= 0.03


def test_fine_reading_falls_back_on_short_signals():
    """Under two 4 s windows the nominal notch stands (the scan's 2.7 Hz-bin fit is off the grid)."""
    assert mains_vote.fine_fundamental_hz(np.zeros(RATE, dtype=np.float32), RATE, 50.21, 1) == 0.0


def test_on_grid_line_half_a_hertz_from_the_centre_is_kept():
    """IA 207: f0' 49.54 beside a 50.00 line, inside the old 0.5 Hz separation, keeps the nominal notches."""
    t = np.arange(SECONDS * RATE) / RATE
    signal = (_hum(49.54) + 0.02 * np.sin(2 * np.pi * 50.0 * t)).astype(np.float32)
    assert mains_vote.nominal_line_holds(signal, RATE, 50.0, 49.54)
    assert not mains_vote.nominal_line_holds(_hum(49.54), RATE, 50.0, 49.54)
    assert not mains_vote.nominal_line_holds(signal, RATE, 50.0, 49.9)
