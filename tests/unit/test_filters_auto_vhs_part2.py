"""Second half of the tests of ``test_filters_auto_vhs`` (split to keep each file's maintainability index at or above 20)."""

from unittest.mock import patch

import numpy as np
import pytest

import modules.enclosure_resonance
import modules.filters
from tests.unit.test_filters_auto_vhs import _pre_denoise_fallback_filter, _rng


@pytest.mark.parametrize(
    ("detected", "expected"),
    [
        (0.0, []),
        (50.0, ["50.0", "100.0"]),
        (60.0, ["60.0", "120.0"]),
        # A harmonic win must still notch the fundamental it belongs to.
        (100.0, ["50.0", "100.0"]),
        (120.0, ["60.0", "120.0"]),
        (59.94, ["59.94", "119.88"]),
        # The series speed gate's speed-shifted fundamental keeps its second harmonic.
        (52.12, ["52.12", "104.24"]),
    ],
)
def test_append_mains_notches_covers_the_fundamental(detected, expected):
    """Locking onto the second harmonic must not leave the fundamental un-notched."""
    filters = []
    modules.filters._append_mains_notches(filters, detected)
    assert [x.split(":")[0].replace("bandreject=f=", "") for x in filters] == expected


def test_noise_floor_samples_the_whole_signal():
    """A loud opening must not set the noise floor for an otherwise quiet recording."""
    sr = 44100
    loud = _rng().normal(0, 0.5, sr * 3)
    quiet = _rng().normal(0, 0.002, sr * 30)
    signal = np.concatenate([loud, quiet]).astype(np.float32)

    nf_db, _ = modules.filters._estimate_noise_floor_and_reduction(signal)
    loud_only, _ = modules.filters._estimate_noise_floor_and_reduction(loud.astype(np.float32))
    assert nf_db < loud_only - 10.0


def test_build_precondition_filter_string_full_suite():
    """Verify pre-conditioning string with DC block, balance, and CRT notch."""
    s = modules.filters._build_precondition_filter_string(
        highpass_freq=45,
        enable_adeclick=True,
        notch_freq=50.0,
        enable_adeclip=True,
        azimuth_delay_ms=0.10,
        enable_dc_block=True,
        balance_db=3.0,
        crt_notch=15625.0,
        resonance_freq=2400.0,
    )
    # Exact stage matching: DC-block highpass and the requested rumble cutoff.
    assert {"highpass=f=2", "highpass=f=45"} <= set(s.split(","))
    assert "pan=stereo" in s
    assert "bandreject=f=15625.0" in s
    assert "bandreject=f=2400.0" in s


@pytest.mark.parametrize(
    ("balance_db", "expected"),
    [
        # Positive means left is louder, so left is the side that must come down.
        (6.0, "pan=stereo|c0=0.501*c0|c1=c1"),
        (3.0, "pan=stereo|c0=0.708*c0|c1=c1"),
        (-6.0, "pan=stereo|c0=c0|c1=0.501*c1"),
        (-3.0, "pan=stereo|c0=c0|c1=0.708*c1"),
    ],
)
def test_balance_correction_attenuates_the_louder_channel(balance_db, expected):
    """Levelling must lower the loud side; lowering the quiet side doubles the imbalance."""
    filters = []
    modules.filters._append_balance_correction(filters, balance_db)
    assert filters == [expected]


@pytest.mark.parametrize("balance_db", [0.0, 0.4, -0.4, 12.1, -12.1, 24.9, -24.9])
def test_balance_correction_skips_negligible_and_ambiguous_imbalances(balance_db):
    """Sub-decibel gaps need no fix; the 12-25 dB band is too uncertain to touch."""
    filters = []
    modules.filters._append_balance_correction(filters, balance_db)
    assert filters == []


def test_balance_correction_boundary_is_inclusive():
    """The maximum correctable imbalance is still corrected."""
    filters = []
    modules.filters._append_balance_correction(filters, modules.filters.BALANCE_MAX_DB)
    assert len(filters) == 1


@pytest.mark.parametrize(
    ("balance_db", "expected"),
    [
        # Positive means left is the live side, so left is mirrored to both.
        (49.7, "pan=stereo|c0=c0|c1=c0"),
        (25.1, "pan=stereo|c0=c0|c1=c0"),
        (-29.9, "pan=stereo|c0=c1|c1=c1"),
        (-53.4, "pan=stereo|c0=c1|c1=c1"),
    ],
)
def test_dead_channel_collapses_to_dual_mono(balance_db, expected):
    """A one-sided recording is centred by mirroring whichever channel is alive."""
    filters = []
    modules.filters._append_balance_correction(filters, balance_db)
    assert filters == [expected]


def test_channel_correlation_separates_stereo_from_dead_channel():
    """Correlation is the evidence that both channels share content."""
    sr = 44100
    t = np.arange(sr, dtype=np.float64) / sr
    live = np.sin(2.0 * np.pi * 440.0 * t)
    silence = _rng().normal(0, 1e-5, len(t))

    assert modules.filters._channel_correlation(live, live) == pytest.approx(1.0)
    assert modules.filters._channel_correlation(live, silence) < 0.3
    assert modules.filters._channel_correlation(live, np.zeros_like(live)) == 0.0


def test_azimuth_skew_ignores_uncorrelated_channels():
    """A lag read off a dead channel is noise, so it must not become an adelay."""
    sr = 44100
    t = np.arange(32768, dtype=np.float64) / sr
    live = np.sin(2.0 * np.pi * 440.0 * t)
    dead = _rng().normal(0, 1e-4, len(t))

    one_sided = np.column_stack([live, dead]).astype(np.float32)
    assert modules.filters._detect_stereo_azimuth_skew(one_sided, sr) == 0.0

    # A correlated pair with a real 5-sample offset is still measured.
    correlated = np.column_stack([live, np.roll(live, 5)]).astype(np.float32)
    assert modules.filters._detect_stereo_azimuth_skew(correlated, sr) != 0.0


@pytest.mark.parametrize(
    ("whine_hz", "expected"),
    [
        (15625.0, 15625.0),
        # A tape running slightly fast shifts the whine off nominal; it is still PAL.
        (15633.0, 15625.0),
        (15660.0, 15625.0),
        (15734.0, 15734.0),
        (15700.0, 15734.0),
    ],
)
def test_crt_flyback_classified_by_nearest_line_rate(whine_hz, expected):
    """An off-nominal whine must still resolve to the standard it belongs to."""
    sr = 44100
    t = np.arange(sr, dtype=np.float64) / sr
    signal = (0.2 * np.sin(2.0 * np.pi * whine_hz * t) + _rng().normal(0, 0.01, len(t))).astype(np.float32)
    assert modules.filters._detect_crt_flyback_notch(signal, sr) == expected


def test_crt_flyback_absent_when_no_whine():
    """Tape-like audio with no line whistle must not report a standard.

    The prominence gate is calibrated against capture spectra, which roll off well
    below the line rate; flat full-band noise is not representative of a VHS rip.
    """
    sr = 44100
    noise = _rng().normal(0, 0.05, sr)
    spectrum = np.fft.rfft(noise)
    spectrum[np.fft.rfftfreq(len(noise), 1.0 / sr) > 12000.0] = 0.0
    tape_like = np.fft.irfft(spectrum, n=len(noise)).astype(np.float32)
    assert modules.filters._detect_crt_flyback_notch(tape_like, sr) == 0.0


@pytest.mark.parametrize(
    ("line_rate_hz", "hum_hz", "expected"),
    [
        # PAL rules out the 60 Hz family, so a stray 60 Hz tone is not "hum".
        (15625.0, 60.0, 0.0),
        (15625.0, 50.0, 50.0),
        # NTSC rules out the 50 Hz family.
        (15734.0, 50.0, 0.0),
        (15734.0, 60.0, 60.0),
        # With no line rate known, both families stay in play.
        (0.0, 60.0, 60.0),
        (0.0, 50.0, 50.0),
    ],
)
def test_mains_candidates_constrained_by_line_rate(line_rate_hz, hum_hz, expected):
    """The video standard fixes which mains frequency is physically possible."""
    sr = 44100
    t = np.arange(32768, dtype=np.float64) / sr
    signal = (0.5 * np.sin(2.0 * np.pi * hum_hz * t)).astype(np.float32)
    assert modules.filters._detect_mains_buzz_notch(signal, sr, line_rate_hz) == expected


def test_build_pre_denoise_surgical_filter():
    """Verify pre-denoise surgical filter graph builds correct notches and rumble cutoff."""
    strategy = {
        "profile": {"notch_hz": 50.0, "crt_notch_hz": 15625.0},
        "precondition_filters": {"highpass_hz": 75, "notch_hz": 50.0, "crt_notch_hz": 15625.0},
    }
    filter_str = modules.filters.build_pre_denoise_surgical_filter(strategy)
    assert isinstance(filter_str, str)
    expected_tokens = (
        "bandreject=f=150.0:width_type=q:w=30",
        "bandreject=f=200.0:width_type=q:w=30",
        "bandreject=f=250.0:width_type=q:w=30",
    )
    assert all(token in filter_str for token in expected_tokens)
    # The second harmonic belongs to pre-conditioning, which always runs before this stage.
    # Notching it here too cascaded Q=15 and Q=30 on the same tone.
    assert "bandreject=f=100.0:width_type=q:w=30" not in filter_str
    assert modules.filters.build_pre_denoise_surgical_filter({}) is None


def test_build_pre_denoise_surgical_filter_leaves_the_harmonics_to_the_canceller_when_told_to():
    """With the switch off and the canceller running the stage has nothing to do; otherwise it notches as before."""
    strategy = {"profile": {"notch_hz": 50.0}}
    kept = modules.filters.build_pre_denoise_surgical_filter(strategy)
    with patch("modules.filters.APL_SURGICAL_MAINS_NOTCH", False):
        assert modules.filters.build_pre_denoise_surgical_filter(strategy, hum_cancel=True) is None
        assert modules.filters.build_pre_denoise_surgical_filter(strategy, hum_cancel=False) == kept
    assert modules.filters.build_pre_denoise_surgical_filter(strategy, hum_cancel=True) == kept


def test_build_pre_denoise_surgical_filter_omits_preconditioned_bands():
    """Bands already handled during pre-conditioning must not be filtered a second time."""
    filter_str = _pre_denoise_fallback_filter()
    assert isinstance(filter_str, str)
    assert "highpass" not in filter_str
    assert "bandreject=f=60.0:width_type=q:w=30" not in filter_str
    assert "bandreject=f=15734.0:width_type=q:w=50" not in filter_str


def test_build_pre_denoise_surgical_filter_notches_the_third_harmonic_only():
    """120 Hz is the second harmonic of 60 Hz mains, already notched during
    pre-conditioning; the surgical pass starts at the third."""
    filter_str = _pre_denoise_fallback_filter()
    assert isinstance(filter_str, str)
    assert "bandreject=f=120.0:width_type=q:w=30" not in filter_str
    assert "bandreject=f=180.0:width_type=q:w=30" in filter_str


def test_build_post_denoise_cleanup_filter():
    """Verify post-denoise cleanup filter builds surgical residual notches."""
    strategy = {
        "profile": {"notch_hz": 60.0, "crt_notch_hz": 15734.0},
        "precondition_filters": {"notch_hz": 60.0, "crt_notch_hz": 15734.0},
    }
    filter_str = modules.filters.build_post_denoise_cleanup_filter(strategy)
    assert "bandreject=f=60.0:width_type=q:w=40" in filter_str
    assert "bandreject=f=15734.0:width_type=q:w=80" in filter_str

    assert modules.filters.build_post_denoise_cleanup_filter({}) is None


def test_cathar_find_quiet_window_bounds(tmp_path):
    """Verify quiet window returns 0.0 when audio is shorter than window duration."""
    import modules.cathar as cathar

    short_wav = tmp_path / "short.wav"
    with patch("modules.cathar._read_mono_samples", return_value=(np.zeros(100, dtype=np.float32), 44100, 0)):
        assert cathar._find_quiet_window(short_wav, duration_s=1.0) == 0.0


def test_cathar_noiseprint_step_regenerates_corrupt_json(tmp_path):
    """Verify corrupt existing noiseprint JSON is unlinked and regenerated."""
    import modules.cathar as cathar

    in_wav = tmp_path / "corrupt_test.wav"
    out_dir = tmp_path / "work"
    out_dir.mkdir()
    corrupt_json = out_dir / f"noise_corrupt_test_single_{cathar.CATHAR_NOISEPRINT_DURATION_S:g}s.np.json"
    corrupt_json.write_text("{invalid json content")

    def fake_execute(_slice_wav, _output_json):
        assert not corrupt_json.exists()
        return corrupt_json

    with (
        patch("modules.cathar._extract_noiseprint_slice", return_value=True),
        patch("modules.cathar._execute_noiseprint", side_effect=fake_execute) as mock_exec,
    ):
        result = cathar._cathar_noiseprint_step(in_wav, out_dir)
        assert result == corrupt_json
        mock_exec.assert_called_once()


def test_snr_margin_measures_programme_above_its_noise_floor(tmp_path):
    """The margin is what decides whether neural denoising can help at all.

    Absolute noise floor cannot make that call: a quiet capture and a healthy one can share
    a floor and behave completely differently. Measured on paired fixtures the mode is
    inert at a 8.9 dB margin and effective at 14.3 dB.
    """
    import soundfile as sf

    rate = 44100
    rng = np.random.default_rng(3)
    time = np.arange(rate * 2) / rate
    loud = (0.3 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)
    quiet_tail = rng.normal(0.0, 0.001, rate).astype(np.float32)
    path = tmp_path / "margin.wav"
    sf.write(str(path), np.concatenate([loud, quiet_tail]), rate, subtype="FLOAT")

    margin = modules.filters.estimate_snr_margin_db(path)
    assert margin is not None
    assert margin > 10.0


def test_snr_margin_returns_none_for_unreadable_audio(tmp_path):
    """An unmeasurable input is reported as unknown so callers skip rather than guess."""
    broken = tmp_path / "broken.wav"
    broken.write_text("not audio")
    assert modules.filters.estimate_snr_margin_db(broken) is None
