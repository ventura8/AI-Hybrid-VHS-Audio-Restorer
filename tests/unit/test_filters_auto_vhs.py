from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf

import modules.enclosure_resonance
import modules.filters


def _rng():
    """Fresh seeded generator so threshold assertions never depend on global RNG state."""
    return np.random.default_rng(20240517)


def test_estimate_noise_floor_and_reduction():
    """Verify noise floor estimation and reduction tier assignments."""
    short_sig = np.zeros(500, dtype=np.float32)
    assert modules.filters._estimate_noise_floor_and_reduction(short_sig) == (-45.0, 12.0)

    clean_sig = _rng().normal(0, 0.0001, 10000).astype(np.float32)
    nf_clean, nr_clean = modules.filters._estimate_noise_floor_and_reduction(clean_sig)
    assert nf_clean < -60.0
    assert nr_clean == 8.0


def test_estimate_noise_floor_and_reduction_on_a_loud_signal():
    """A loud noise floor takes the strongest reduction tier."""
    loud_sig = _rng().normal(0, 0.1, 10000).astype(np.float32)
    nf_loud, nr_loud = modules.filters._estimate_noise_floor_and_reduction(loud_sig)
    assert nf_loud > -35.0
    assert nr_loud == 16.0


def test_detect_mains_buzz_notch():
    """Verify 50Hz and 60Hz hum peak detection."""
    sr = 44100
    n = 32768
    t = np.arange(n, dtype=np.float32) / float(sr)
    hum_50 = (0.5 * np.sin(2.0 * np.pi * 50.0 * t)).astype(np.float32)
    assert modules.filters._detect_mains_buzz_notch(hum_50, sr) == 50.0

    hum_60 = (0.5 * np.sin(2.0 * np.pi * 60.0 * t)).astype(np.float32)
    assert modules.filters._detect_mains_buzz_notch(hum_60, sr) == 60.0

    silence = np.zeros(100, dtype=np.float32)
    assert modules.filters._detect_mains_buzz_notch(silence, sr) == 0.0


def test_detect_low_frequency_rumble():
    """Verify sub-bass motor rumble frequency detection."""
    sr = 44100
    n = 16384
    t = np.arange(n, dtype=np.float32) / float(sr)
    rumble = (0.8 * np.sin(2.0 * np.pi * 35.0 * t)).astype(np.float32)
    assert modules.filters._detect_low_frequency_rumble(rumble, sr) >= 60

    silence = np.zeros(100, dtype=np.float32)
    assert modules.filters._detect_low_frequency_rumble(silence, sr) == 60


def test_detect_click_density():
    """Verify pop/click impulse detection."""
    sig = np.zeros(5000, dtype=np.float32)
    sig[::100] = 1.0
    assert modules.filters._detect_click_density(sig) is True

    smooth = np.linspace(0, 1.0, 5000, dtype=np.float32)
    assert modules.filters._detect_click_density(smooth) is False


def test_analyze_vhs_audio_profile(tmp_path):
    """Verify profile extraction from audio file."""
    wav_path = tmp_path / "test_prof.wav"
    sr = 44100
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    data = (0.3 * np.sin(2 * np.pi * 50 * t)).astype(np.float32)
    sf.write(str(wav_path), data, sr)

    prof = modules.filters._analyze_vhs_audio_profile(wav_path)
    assert "nr" in prof
    assert "nf" in prof
    assert "highpass" in prof
    assert prof["notch"] == 50.0


@patch("modules.filters.is_valid_audio", new=MagicMock(return_value=True))
def test_filter_auto_vhs_native_step_skips_when_valid(tmp_path):
    """Step skips filtering if output is already valid."""
    orig = tmp_path / "orig.wav"
    out_dir = tmp_path / "out_dir"
    out_dir.mkdir()
    result = modules.filters._filter_auto_vhs_native_step(orig, out_dir)
    assert result == out_dir / "auto_vhs_filtered_orig.wav"


@patch("modules.filters.attempt_cpu_run_with_retry")
@patch("modules.filters.is_valid_audio")
def test_filter_auto_vhs_native_step_success(mock_valid, mock_retry, tmp_path):
    """Step analyzes audio, runs filter command, and promotes output."""
    mock_valid.side_effect = [False, True]
    orig = tmp_path / "orig.wav"
    orig.write_text("audio")
    out_dir = tmp_path / "out_dir"
    out_dir.mkdir()

    output_wav = out_dir / "auto_vhs_filtered_orig.wav"
    tmp_wav = output_wav.with_suffix(".tmp.wav")

    def fake_retry(*_args, **_kwargs):
        tmp_wav.write_text("filtered")
        return True

    mock_retry.side_effect = fake_retry
    with patch(
        "modules.filters._analyze_vhs_audio_profile",
        return_value={"nr": 12.0, "nf": -45.0, "tn": True, "highpass": 60, "adeclick": True, "notch": 0.0},
    ):
        res = modules.filters._filter_auto_vhs_native_step(orig, out_dir)
        assert res == output_wav
        assert output_wav.exists()


def test_detect_click_density_short_signal():
    """Verify click detector fallback on short signal."""
    assert modules.filters._detect_click_density(np.zeros(100, dtype=np.float32)) is True


def test_detect_low_frequency_rumble_tiers():
    """Verify 45Hz and 0Hz tiers in low frequency rumble detector."""
    sr = 44100
    t = np.arange(16384, dtype=np.float32) / float(sr)
    tone_45 = (0.2 * np.sin(2.0 * np.pi * 35.0 * t) + 0.8 * np.sin(2.0 * np.pi * 500.0 * t)).astype(np.float32)
    assert modules.filters._detect_low_frequency_rumble(tone_45, sr) == 45

    high_tone = (0.8 * np.sin(2.0 * np.pi * 1500.0 * t)).astype(np.float32)
    assert modules.filters._detect_low_frequency_rumble(high_tone, sr) == 0


def test_read_audio_for_analysis_stereo_and_fallbacks(tmp_path):
    """Test stereo downmix and fallback behavior when soundfile fails or is missing."""
    sr = 44100
    t = np.arange(16384, dtype=np.float32) / float(sr)
    high_tone = (0.8 * np.sin(2.0 * np.pi * 1500.0 * t)).astype(np.float32)
    stereo_path = tmp_path / "stereo.wav"
    stereo_data = np.column_stack([high_tone, high_tone])
    sf.write(str(stereo_path), stereo_data, sr)

    prof = modules.filters._analyze_vhs_audio_profile(stereo_path)
    assert prof["highpass"] == 0

    with patch("modules.filters.sf.read", side_effect=RuntimeError("Corrupt audio")):
        assert modules.filters._read_audio_for_analysis(stereo_path) == (None, None)

    with patch("modules.filters.sf", None):
        assert modules.filters._read_audio_for_analysis(stereo_path) == (None, None)
        assert modules.filters._analyze_vhs_audio_profile(stereo_path)["nr"] == 12.0


@pytest.mark.parametrize(
    "notch_freq,expected_count,expected_snippet",
    [
        (0.0, 0, None),
        (50.0, 2, "f=50.0"),
        (59.94, 2, "f=59.94"),
        (60.0, 2, "f=60.0"),
        # A harmonic now also pulls in the fundamental it belongs to.
        (120.0, 2, "f=60.0"),
        (100.0, 2, "f=50.0"),
    ],
)
def test_append_notch_filters(notch_freq, expected_count, expected_snippet):
    """Verify fundamental and harmonic notch generation."""
    filters = []
    modules.filters._append_notch_filters(filters, notch_freq)
    assert len(filters) == expected_count
    if expected_snippet:
        assert expected_snippet in filters[0]


def test_detect_analog_clipping():
    """Verify clipped analog peak detection."""
    clean = np.sin(np.linspace(0, 100, 2048, dtype=np.float32)) * 0.8
    assert not modules.filters._detect_analog_clipping(clean)

    clipped = np.clip(np.sin(np.linspace(0, 100, 2048, dtype=np.float32)) * 1.5, -1.0, 1.0)
    assert modules.filters._detect_analog_clipping(clipped)
    assert not modules.filters._detect_analog_clipping(np.zeros(10, dtype=np.float32))


def test_detect_stereo_azimuth_skew():
    """Verify sub-millisecond inter-channel time delay estimation."""
    sr = 44100
    t = np.arange(4096, dtype=np.float32)
    left = np.sin(2.0 * np.pi * 440.0 * t / sr)
    right = np.roll(left, 5)  # 5 sample delay
    stereo = np.column_stack([left, right])

    skew_ms = modules.filters._detect_stereo_azimuth_skew(stereo, sr)
    assert abs(skew_ms) > 0.0
    assert modules.filters._detect_stereo_azimuth_skew(None, sr) == 0.0
    assert modules.filters._detect_stereo_azimuth_skew(left, sr) == 0.0


def test_build_precondition_filter_string_advanced():
    """Verify composite pre-conditioning filter string with declip and azimuth."""
    s_full = modules.filters._build_precondition_filter_string(
        highpass_freq=60,
        enable_adeclick=True,
        notch_freq=50.0,
        enable_adeclip=True,
        azimuth_delay_ms=0.15,
    )
    assert "adeclip" in s_full
    assert "adelay=7S|0" in s_full
    assert "bandreject=f=50.0" in s_full

    s_neg = modules.filters._build_precondition_filter_string(
        highpass_freq=0,
        enable_adeclick=False,
        notch_freq=0.0,
        enable_adeclip=False,
        azimuth_delay_ms=-0.25,
    )
    assert s_neg == "adelay=0|11S"


def test_detect_crt_flyback_notch():
    """Verify detection of 15.625kHz / 15.734kHz CRT flyback spikes."""
    sr = 48000
    t = np.arange(32768, dtype=np.float32)
    sig = np.sin(2.0 * np.pi * 15625.0 * t / sr) + _rng().normal(0, 0.05, len(t)).astype(np.float32)
    crt_hz = modules.filters._detect_crt_flyback_notch(sig, sr)
    assert crt_hz == 15625.0
    assert modules.filters._detect_crt_flyback_notch(np.zeros(10, dtype=np.float32), sr) == 0.0


def test_detect_dc_offset_bias():
    """Verify detection of hardware digitizer DC voltage bias."""
    clean = np.zeros(2048, dtype=np.float32)
    assert not modules.filters._detect_dc_offset_bias(clean)
    biased = np.ones(2048, dtype=np.float32) * 0.02
    assert modules.filters._detect_dc_offset_bias(biased)
    assert not modules.filters._detect_dc_offset_bias(np.zeros(10, dtype=np.float32))


def test_detect_stereo_balance_imbalance():
    """Verify stereo Left/Right channel volume imbalance calculation."""
    left = np.ones(4096, dtype=np.float32)
    right = np.ones(4096, dtype=np.float32) * 0.5  # ~6 dB difference
    stereo = np.column_stack([left, right])
    diff_db = modules.filters._detect_stereo_balance_imbalance(stereo)
    assert diff_db > 5.0
    assert modules.filters._detect_stereo_balance_imbalance(None) == 0.0


def _resonant_noise(sr, centre_hz, q_factor, seconds=3):
    """Shapes white noise with a resonance envelope, as a housing cavity would."""
    count = sr * seconds
    noise = _rng().normal(0, 0.05, count)
    spectrum = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(count, 1.0 / sr)
    bandwidth = centre_hz / q_factor
    envelope = 1.0 + 40.0 / (1.0 + ((freqs - centre_hz) / (bandwidth / 2.0)) ** 2)
    shaped = np.fft.irfft(spectrum * envelope, n=count)
    tone = 0.3 * np.sin(2.0 * np.pi * 440.0 * np.arange(count) / sr)
    return (shaped + tone).astype(np.float32)


def test_detect_enclosure_resonance_notch():
    """A genuine housing resonance is detected by its broad, high-contrast bump."""
    sr = 44100
    res_hz = modules.filters._detect_enclosure_resonance_notch(_resonant_noise(sr, 2500.0, 15.0), sr)
    assert abs(res_hz - 2500.0) < 120.0
    assert modules.filters._detect_enclosure_resonance_notch(np.zeros(10, dtype=np.float32), sr) == 0.0


def test_resonance_detector_ignores_tones_and_speech_formants():
    """Speech formants and harmonics live in the same band and must not be notched."""
    sr = 44100
    t = np.arange(sr * 3, dtype=np.float64) / sr
    noise = _rng().normal(0, 0.05, len(t))

    pure_tone = (0.3 * np.sin(2.0 * np.pi * 2000.0 * t) + noise).astype(np.float32)
    assert modules.filters._detect_enclosure_resonance_notch(pure_tone, sr) == 0.0

    harmonics = sum(0.3 / k * np.sin(2.0 * np.pi * 150.0 * k * t) for k in range(1, 12))
    voice = (harmonics + noise).astype(np.float32)
    assert modules.filters._detect_enclosure_resonance_notch(voice, sr) == 0.0


@pytest.mark.parametrize(
    ("contrast", "width_hz", "expected"),
    [
        (25.0, 200.0, True),
        (19.9, 200.0, False),
        (25.0, 49.0, False),
        (25.0, 401.0, False),
        (25.0, 50.0, True),
        (25.0, 400.0, True),
    ],
)
def test_is_resonance_shaped(contrast, width_hz, expected):
    """Only a high-contrast bump of moderate width counts as a resonance."""
    assert modules.enclosure_resonance._is_resonance_shaped(contrast, width_hz) is expected


def _pre_denoise_fallback_filter():
    """Builds the pre-denoise filter from a profile-only strategy (no precondition record)."""
    strategy = {
        "profile": {"highpass_hz": 80, "notch_hz": 60.0, "crt_notch_hz": 15734.0},
    }
    return modules.filters.build_pre_denoise_surgical_filter(strategy)
