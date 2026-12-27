"""Review fixes to `mains_notch_center: measured`: block-wise spectra, the nearest bin, the fine line's own gates, 48 kHz.

The measured centre's spectra are taken a block of frames at a time (`modules/mains_spectra.py`) and once per scan
(`mains_vote.MeasuredSpectra`), so a 3-4 h tape no longer holds every frame's spectrum; the readings are the
whole-file arrays' up to summation order. 'nominal' keeps every graph byte for byte.
"""

from unittest.mock import patch

import numpy as np
import pytest

from modules import filters, mains_spectra, mains_vote, spectral_denoise

SECONDS = 12


def _hum(f0_hz, rate, harmonics=range(1, 5), scale=0.02, seconds=SECONDS):
    """A steady series on `f0_hz` over white noise whose level swells, so the quiet frames are a real choice."""
    t = np.arange(int(seconds * rate)) / rate
    swell = 1.0 + 0.9 * np.sin(2 * np.pi * 0.07 * t)
    noise = 0.005 * swell * np.random.default_rng(5).standard_normal(t.size)
    return (noise + sum((scale / k) * np.sin(2 * np.pi * f0_hz * k * t) for k in harmonics)).astype(np.float32)


def _centre(signal, rate, notch):
    with patch.object(mains_vote, "MAINS_NOTCH_CENTER", "measured"), patch("modules.mains_vote.log_msg"):
        return mains_vote.notch_centre(signal, rate, notch)


def _whole_file_quiet(signal, rate):
    """The whole-file reading the block-wise one replaces (`frame_powers`, then the quiet 30%)."""
    freqs, power, level = spectral_denoise.frame_powers(signal, rate)
    return freqs, power[:, level <= np.quantile(level, spectral_denoise.QUIET_FRACTION)]


def _whole_file_fine(signal, rate):
    size = int(mains_vote.MEASURED_FINE_WINDOW_S * rate)
    count = len(signal) // size
    power = np.abs(np.fft.rfft(np.asarray(signal[: count * size]).reshape(count, size) * np.hanning(size), axis=1)) ** 2
    level = power.sum(axis=1)
    return power[level <= np.quantile(level, spectral_denoise.QUIET_FRACTION)].mean(axis=0)


@pytest.mark.parametrize("rate", [44100, 48000])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_block_wise_spectra_are_the_whole_file_ones(rate, dtype):
    """Same frames, same quiet choice, same power (float32 to its own precision), across several blocks."""
    signal = _hum(52.12, rate, seconds=37.3).astype(dtype)
    with patch.object(mains_spectra, "BLOCK_FRAMES", 7):
        freqs, quiet = mains_vote._quiet_frames(signal, rate)
        _freqs, mean = mains_vote._quiet_mean_psd(signal, rate)
    whole_freqs, whole = _whole_file_quiet(signal, rate)
    tolerance = {np.float64: 1e-6, np.float32: 2e-3}[dtype]
    assert np.array_equal(freqs, whole_freqs)
    assert np.allclose(quiet, whole, rtol=tolerance, atol=tolerance * whole.max())
    assert np.allclose(mean, whole.mean(axis=1), rtol=tolerance, atol=tolerance * whole.max())


@pytest.mark.parametrize("rate", [44100, 48000])
def test_block_wise_fine_windows_are_the_whole_file_ones(rate):
    """The 4 s windows' quiet mean, block by block, and the STFT's frame count, as the whole-file arrays."""
    signal = _hum(52.12, rate, seconds=37.3)
    with patch.object(mains_spectra, "BLOCK_FRAMES", 3):
        _fine_freqs, fine = mains_vote._fine_quiet_psd(signal, rate)
    assert np.allclose(fine, _whole_file_fine(signal, rate), rtol=1e-9)
    assert mains_spectra.stft_frame_count(len(signal)) == spectral_denoise.frame_powers(signal, rate)[1].shape[1]


def test_the_spectra_are_taken_once_per_scan():
    """`centre_entry` reads the STFT quiet mean once and the 4 s windows once, the on-grid check included."""
    signal = _hum(52.12, 44100) + 0.005 * np.sin(2 * np.pi * 50.0 * np.arange(SECONDS * 44100) / 44100)
    with (
        patch.object(mains_vote, "MAINS_NOTCH_CENTER", "measured"),
        patch("modules.mains_vote.log_msg"),
        patch.object(mains_vote, "_quiet_mean_psd", wraps=mains_vote._quiet_mean_psd) as quiet,
        patch.object(mains_vote, "_fine_quiet_psd", wraps=mains_vote._fine_quiet_psd) as fine,
    ):
        entry = mains_vote.centre_entry(signal.astype(np.float32), 44100, 50.0)
    assert entry["notch_keep_nominal"]
    assert abs(entry["notch_centre_hz"] - 52.12) <= 0.1
    assert quiet.call_count == 1
    assert fine.call_count == 1


@pytest.mark.parametrize(("f0_hz", "notch"), [(52.12, 50.0), (52.12, 100.0), (58.68, 60.0), (58.68, 120.0), (49.08, 100.0)])
def test_48_khz_reads_the_same_centre(f0_hz, notch):
    """At 48 kHz (and under an h2 vote, 100 or 120 Hz) the centre is the tape's line, as at 44.1."""
    assert abs(_centre(_hum(f0_hz, 48000), 48000, notch) - f0_hz) <= 0.03
    assert abs(_centre(_hum(f0_hz, 44100), 44100, notch) - f0_hz) <= 0.03


@pytest.mark.parametrize("rate", [44100, 48000])
def test_h2_only_hum_under_an_h2_vote_is_centred(rate):
    """Hum carried by its second harmonic alone (no fundamental), voted 100 / 120: f0' is the line over two."""
    assert abs(_centre(_hum(52.12, rate, harmonics=(2, 4)), rate, 100.0) - 52.12) <= 0.03
    assert abs(_centre(_hum(58.68, rate, harmonics=(2, 4)), rate, 120.0) - 58.68) <= 0.03


@pytest.mark.parametrize("rate", [44100, 48000])
def test_on_grid_hum_keeps_nominal_at_both_rates(rate):
    """On-grid hum, at either rate and under an h1 or h2 vote, keeps the nominal centre."""
    assert _centre(_hum(50.0, rate), rate, 50.0) == 0.0
    assert _centre(_hum(60.0, rate), rate, 120.0) == 0.0


def test_the_strongest_line_is_read_at_its_nearest_bin():
    """A line fitted just under a bin's centre is read at that bin, not the one above (searchsorted's first bin >=)."""
    freqs = np.arange(0.0, 200.0, 2.0)
    psd = np.ones(freqs.size)
    psd[25], psd[26] = 100.0, 1.0  # 50 Hz strong, 52 Hz weak
    psd[27] = 50.0  # 54 Hz: weaker than 50
    with patch.object(mains_vote, "quiet_lines_hz", return_value=np.array([49.9, 53.9])):
        assert mains_vote._strongest_line_near(freqs, psd, 50.0) == 49.9


def test_a_fine_fit_that_leaves_the_family_is_refused():
    """The coarse fit inside 5%, the fine line outside it: the nominal notch stays."""
    with patch.object(mains_vote, "fine_fundamental_hz", return_value=52.6):
        spectra = mains_vote.MeasuredSpectra(np.zeros(10), 44100)
        assert mains_vote._snapped_centre(spectra, 52.4, 1, 50.0) == 0.0
    with patch.object(mains_vote, "fine_fundamental_hz", return_value=52.3):
        assert mains_vote._snapped_centre(spectra, 52.4, 1, 50.0) == 52.3


def test_the_fine_reading_needs_a_line_of_its_own():
    """No line in the fine search band (noise, or a skirt rising to its edge) reads 0.0: no centre."""
    rate = 44100
    assert mains_vote.fine_fundamental_hz(_hum(50.0, rate, harmonics=(), scale=0.0, seconds=120), rate, 52.12, 1) == 0.0
    edge = _hum(53.7, rate, harmonics=(1,))
    assert mains_vote.fine_fundamental_hz(edge, rate, 52.12, 1) == 0.0
    assert abs(mains_vote.fine_fundamental_hz(_hum(52.12, rate), rate, 52.0, 1) - 52.12) <= 0.03
    with patch.object(mains_vote, "fine_fundamental_hz", return_value=0.0):
        assert mains_vote._snapped_centre(mains_vote.MeasuredSpectra(edge, rate), 52.12, 1, 50.0) == 0.0


@pytest.mark.parametrize(
    ("profile", "graph"),
    [
        ({"notch_hz": 50.0}, "highpass=f=80,adeclick,bandreject=f=50.0:width_type=q:w=15,bandreject=f=100.0:width_type=q:w=15"),
        ({"notch_hz": 60.0}, "highpass=f=80,adeclick,bandreject=f=60.0:width_type=q:w=15,bandreject=f=120.0:width_type=q:w=15"),
        ({"notch_hz": 100.0}, "highpass=f=80,adeclick,bandreject=f=50.0:width_type=q:w=15,bandreject=f=100.0:width_type=q:w=15"),
    ],
)
def test_nominal_pre_conditioning_graph_is_byte_identical(profile, graph):
    """Under 'nominal' the scan reports no centre and the pre-conditioning graph is the shipped string."""
    with patch.object(mains_vote, "MAINS_NOTCH_CENTER", "nominal"):
        entry = mains_vote.centre_entry(_hum(52.12, 48000), 48000, profile["notch_hz"])
    assert not entry
    assert filters._precondition_filter_from_config({**profile, **entry}) == graph
