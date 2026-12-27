"""The reference suppressor's gain upgrades (modules/suppressor_gain.py): off keeps the samples, cepstral smoothing
lowers musical noise, OM-LSA follows the speech presence, and the masking floor never cuts hiss under its threshold."""

import numpy as np
import pytest
import scipy.signal
import soundfile as sf

from modules import reference_suppress, spectral_suppress, suppressor_gain
from modules.blend_weights import FRAME, HOP

RATE = 44100
SETTINGS = {"noise_bias": 1.0, "gain_floor_db": -20.0, "dd_alpha": 0.96}
HISS_RMS = 0.003


def _speech_in_hiss(seconds=10.0, seed=7):
    """Voiced bursts (a 140 Hz harmonic series, 0.6 s on, 0.9 s off) in stationary white hiss; the noise-only mask per
    sample."""
    rng = np.random.default_rng(seed)
    time = np.arange(int(seconds * RATE)) / RATE
    voiced = sum(np.sin(2.0 * np.pi * 140.0 * k * time) / k for k in range(1, 25))
    gate = ((time % 1.5) < 0.6).astype(np.float64)
    envelope = scipy.signal.lfilter([0.01], [1.0, -0.99], gate)
    hiss = HISS_RMS * rng.standard_normal(len(time))
    return (0.2 * envelope * voiced + hiss).astype(np.float32), envelope < 1e-4


def _write(path, samples):
    sf.write(str(path), samples, RATE, subtype="FLOAT")
    return path


def _spectra(samples):
    """The suppressor's grid: (frames x 1 channel x bins), square-root Hann, one frame per hop."""
    window = np.sqrt(scipy.signal.get_window("hann", FRAME, fftbins=True))
    frames = np.lib.stride_tricks.sliding_window_view(samples.astype(np.float64), FRAME)[::HOP]
    return np.fft.rfft(frames * window, axis=-1)[:, np.newaxis, :]


def _noise_frames(mask):
    """The STFT frames wholly inside the noise-only samples."""
    count = 1 + (len(mask) - FRAME) // HOP
    return np.array([mask[start:stop].all() for start, stop in ((i * HOP, i * HOP + FRAME) for i in range(count))])


def _musical_noise(samples, quiet):
    """The proxy: the variance (dB^2) of the isolated spectral peaks (3 x 3 local maxima) in the noise-only frames, each
    bin read against its own median over those frames, so a steady spectral shape (a per-band floor) is not counted."""
    level = 10.0 * np.log10(np.abs(_spectra(samples)[:, 0, :]) ** 2 + 1e-20)
    quiet = quiet[: len(level)]
    level = level - np.median(level[quiet], axis=0)[np.newaxis, :]
    peaks = level == scipy.ndimage.maximum_filter(level, size=3)
    peaks &= quiet[:, np.newaxis]
    return float(np.var(level[peaks]))


def _patch(monkeypatch, **flags):
    for name in suppressor_gain.UPGRADES:
        monkeypatch.setattr(suppressor_gain, f"SUPPRESS_{name.upper()}", flags.get(name, False))


def _run(tmp_path, monkeypatch, name, **flags):
    _patch(monkeypatch, **flags)
    samples, _quiet = _speech_in_hiss()
    source = _write(tmp_path / "source.wav", samples)
    result = reference_suppress.suppress(source, source, tmp_path / name, dict(SETTINGS))
    return sf.read(str(result), dtype="float64")[0], result


def test_every_key_off_keeps_the_samples_and_the_name(tmp_path, monkeypatch):
    out, path = _run(tmp_path, monkeypatch, "off")
    shipped = tmp_path / "shipped.wav"
    spectral_suppress.suppress_by_reference(tmp_path / "source.wav", tmp_path / "source.wav", shipped, **SETTINGS)
    assert np.array_equal(out, sf.read(str(shipped), dtype="float64")[0])
    assert path == reference_suppress.target_for(tmp_path / "source.wav", tmp_path / "off", SETTINGS)
    assert suppressor_gain.with_upgrades(SETTINGS) == SETTINGS


def test_the_upgraded_class_with_no_upgrade_matches_the_shipped_estimator(tmp_path):
    samples, _quiet = _speech_in_hiss(seconds=3.0)
    source = _write(tmp_path / "s.wav", samples)
    spectra = _spectra(samples)
    noise = np.mean(np.abs(spectra[:20]) ** 2, axis=(0, 1))
    shipped = spectral_suppress.ReferenceSuppressor(noise, 1.0, -20.0, 0.96).apply_pair(spectra, spectra)
    upgraded = suppressor_gain.UpgradedSuppressor(noise, 1.0, -20.0, 0.96, upgrades=frozenset(), reference_wav=source)
    assert np.allclose(upgraded.apply_pair(spectra, spectra), shipped, rtol=0.0, atol=1e-12)


def test_a_key_on_names_the_output_apart(tmp_path, monkeypatch):
    _patch(monkeypatch, omlsa_gain=True)
    settings = suppressor_gain.with_upgrades(SETTINGS)
    assert settings[suppressor_gain.OMLSA] == 1.0
    assert reference_suppress.target_for(tmp_path / "a.wav", tmp_path, settings) != reference_suppress.target_for(
        tmp_path / "a.wav", tmp_path, SETTINGS
    )


def test_cepstral_smoothing_lowers_musical_noise(tmp_path, monkeypatch):
    _samples, quiet = _speech_in_hiss()
    frames = _noise_frames(quiet)
    plain, _path = _run(tmp_path, monkeypatch, "dd")
    smoothed, _path = _run(tmp_path, monkeypatch, "cepstral", cepstral_smoothing=True)
    assert _musical_noise(smoothed, frames) < 0.8 * _musical_noise(plain, frames)


def test_every_upgrade_together_runs_and_only_removes(tmp_path, monkeypatch):
    out, path = _run(tmp_path, monkeypatch, "all", cepstral_smoothing=True, omlsa_gain=True, masking_floor=True)
    source = sf.read(str(tmp_path / "source.wav"), dtype="float64")[0]
    assert path.name.startswith("referenced_")
    assert np.all(np.isfinite(out))
    assert np.sqrt(np.mean(out**2)) < np.sqrt(np.mean(source**2))


def test_the_masking_floor_never_cuts_hiss_under_its_masked_threshold(tmp_path):
    samples, _quiet = _speech_in_hiss(seconds=4.0)
    source = _write(tmp_path / "s.wav", samples)
    spectra = _spectra(samples)
    noise = (HISS_RMS**2) * np.sum(scipy.signal.get_window("hann", FRAME, fftbins=True)) * np.ones(FRAME // 2 + 1)
    chosen = frozenset({suppressor_gain.MASKING, suppressor_gain.OMLSA})
    upgraded = suppressor_gain.UpgradedSuppressor(noise, 2.0, -40.0, 0.96, upgrades=chosen, reference_wav=source)
    gain = np.abs(upgraded.apply_pair(spectra, spectra)[:, 0, :]) / np.maximum(np.abs(spectra[:, 0, :]), 1e-20)
    floor = suppressor_gain.MaskingFloor(noise, RATE, suppressor_gain.spl_offset_db(source), 10.0 ** (-40.0 / 20.0))
    threshold = floor.thresholds(np.mean(np.abs(spectra) ** 2, axis=1) * suppressor_gain.MEAN_SQUARE_SCALE)
    threshold_ms = threshold / 10.0 ** (floor.spl_db / 10.0)
    left = floor.grid.band_power(gain**2 * noise[np.newaxis, :] * suppressor_gain.MEAN_SQUARE_SCALE)
    assert np.all(left >= np.minimum(threshold_ms, floor.hiss[np.newaxis, :]) * (1.0 - 1e-9))
    assert np.any(threshold_ms < floor.hiss[np.newaxis, :])


def test_the_masking_floor_rows_stay_between_the_gain_floor_and_one(tmp_path):
    samples, _quiet = _speech_in_hiss(seconds=2.0)
    source = _write(tmp_path / "s.wav", samples)
    spectra = _spectra(samples)
    noise = np.mean(np.abs(spectra[-10:]) ** 2, axis=(0, 1))
    floor = suppressor_gain.MaskingFloor(noise, RATE, suppressor_gain.spl_offset_db(source), 0.1)
    rows = floor.rows(np.mean(np.abs(spectra) ** 2, axis=1))
    assert rows.shape == (len(spectra), FRAME // 2 + 1)
    assert rows.min() >= 0.1
    assert rows.max() <= 1.0
    assert rows[:, 0].max() == pytest.approx(0.1)


def test_presence_follows_the_snr():
    gamma, xi = np.array([1.0, 100.0]), np.array([0.01, 100.0])
    presence = suppressor_gain.presence_probability(gamma, xi, np.array([0.5, 0.5]))
    assert presence[0] < 0.5 < 0.99 < presence[1]
    gain = suppressor_gain.omlsa_gain(np.array([0.5, 0.9]), np.array([0.0, 1.0]), 0.1)
    assert gain == pytest.approx([0.1, 0.9])


def test_the_absence_estimate_starts_capped_and_falls_on_speech():
    estimator = suppressor_gain.AbsenceEstimator(RATE)
    assert np.all(estimator.current(64) == suppressor_gain.Q_MAX)
    estimator.update(np.full(64, 10.0))
    assert np.all(estimator.current(64)[10:-10] == 0.0)
    estimator.update(np.full(64, 1e-4))
    assert estimator.current(64)[32] == 0.0
    quiet = suppressor_gain.AbsenceEstimator(RATE)
    quiet.update(np.full(64, 1e-3))
    assert np.all(quiet.current(64) == suppressor_gain.Q_MAX)


def _paper_betas(rate):
    """Breithaupt's three constants at `rate`'s hop."""
    return [suppressor_gain.per_hop(beta, suppressor_gain.BREITHAUPT_HOP_S, rate) for beta in (0.5, 0.7, 0.97)]


def test_the_cepstral_bands_scale_with_the_rate():
    envelope, middle, fine = _paper_betas(16000)
    at_paper = suppressor_gain.cepstral_betas(16000, 257)
    assert at_paper[2] == envelope
    assert at_paper[3] == middle
    assert at_paper[19] == middle
    assert at_paper[20] == fine
    envelope, middle, fine = _paper_betas(48000)
    at_48k = suppressor_gain.cepstral_betas(48000, 1025)
    assert at_48k[8] == envelope
    assert at_48k[9] == middle
    assert at_48k[59] == middle
    assert at_48k[60] == fine


def test_the_per_frame_constants_keep_their_time_constant():
    rate = 16000.0
    paper_hop_s = suppressor_gain.HOP / rate / 2.0
    assert suppressor_gain.per_hop(0.7, paper_hop_s, rate) == pytest.approx(0.49)
    assert suppressor_gain.AbsenceEstimator(44100).beta == pytest.approx(0.7 ** ((1024 / 44100) / 0.008))


def test_the_pitch_quefrency_is_let_through():
    smoother = suppressor_gain.CepstralSmoother(RATE)
    flat = np.zeros(len(smoother.betas))
    assert smoother._betas_for(flat) is smoother.betas
    peaked = flat.copy()
    peaked[RATE // 140] = 1.0
    betas = smoother._betas_for(peaked)
    assert betas[RATE // 140] == smoother.pitch_beta < suppressor_gain.PITCH_BETA
    assert betas[RATE // 140 + 20] == smoother.betas[RATE // 140 + 20]


def test_the_loud_level_of_a_short_file_reads_the_floor(tmp_path):
    short = _write(tmp_path / "short.wav", np.zeros(100, dtype=np.float32))
    assert suppressor_gain.loud_power(short) == suppressor_gain.EPS
