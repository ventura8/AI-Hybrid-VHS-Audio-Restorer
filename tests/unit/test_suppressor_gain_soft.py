"""The suppressor's soft guard and cepstral soft prior (modules/suppressor_gain.py): each only raises the gain, and a
reference that cannot be matched gives no output."""

import numpy as np
import scipy.signal
import soundfile as sf

from modules import spectral_suppress, suppressor_gain
from modules.blend_weights import FRAME, HOP

RATE = 44100


def _samples(seconds=2.0, seed=3):
    rng = np.random.default_rng(seed)
    time = np.arange(int(seconds * RATE)) / RATE
    voiced = sum(np.sin(2.0 * np.pi * 160.0 * k * time) / k for k in range(1, 30))
    gate = ((time % 1.0) < 0.5).astype(np.float64)
    return (0.1 * gate * voiced + 0.003 * rng.standard_normal(len(time))).astype(np.float32)


def _setup(tmp_path):
    samples = _samples()
    path = tmp_path / "s.wav"
    sf.write(str(path), samples, RATE, subtype="FLOAT")
    window = np.sqrt(scipy.signal.get_window("hann", FRAME, fftbins=True))
    frames = np.lib.stride_tricks.sliding_window_view(samples.astype(np.float64), FRAME)[::HOP]
    spectra = np.fft.rfft(frames * window, axis=-1)[:, np.newaxis, :]
    noise = np.mean(np.abs(spectra[-10:]) ** 2, axis=(0, 1)) + 1e-12
    return path, spectra, noise


def _render(path, spectra, noise, upgrades, **soft):
    chosen = frozenset(upgrades)
    suppressor = suppressor_gain.UpgradedSuppressor(noise, 1.0, -30.0, 0.96, upgrades=chosen, reference_wav=path, **soft)
    return suppressor.apply_pair(spectra, spectra)


def test_the_soft_guard_never_lowers_the_upgraded_gain(tmp_path):
    path, spectra, noise = _setup(tmp_path)
    plain = _render(path, spectra, noise, [suppressor_gain.OMLSA])
    guarded = _render(path, spectra, noise, [suppressor_gain.OMLSA], soft_guard=True)
    assert np.all(np.abs(guarded) >= np.abs(plain) - 1e-9)
    assert not np.allclose(guarded, plain)


def test_the_soft_prior_never_lowers_the_cepstral_gain(tmp_path):
    path, spectra, noise = _setup(tmp_path)
    plain = _render(path, spectra, noise, [suppressor_gain.CEPSTRAL])
    raised = _render(path, spectra, noise, [suppressor_gain.CEPSTRAL], soft_prior=True)
    assert np.isfinite(raised).all()
    assert np.sum(np.abs(raised) ** 2) >= np.sum(np.abs(plain) ** 2) - 1e-9


def test_the_soft_prior_needs_cepstral_smoothing(tmp_path):
    path, _spectra, noise = _setup(tmp_path)
    chosen = frozenset([suppressor_gain.OMLSA])
    suppressor = suppressor_gain.UpgradedSuppressor(noise, 1.0, -30.0, 0.96, upgrades=chosen, reference_wav=path, soft_prior=True)
    assert suppressor.soft_prior is None
    assert suppressor.soft is None


def test_the_soft_weights_keep_only_the_band():
    power = np.full((5, 4), 100.0)
    band = np.array([False, True, True, False])
    weights = suppressor_gain.soft_weights(power, np.ones(4), band)
    assert weights.shape == (5, 4)
    assert np.all(weights[:, 1:3] == 1.0)
    assert np.all(weights <= 1.0)


def test_an_unmatched_reference_gives_no_output(tmp_path, monkeypatch):
    monkeypatch.setattr(spectral_suppress, "matched_reference_or_none", lambda *_args: None)
    out = suppressor_gain.suppress_by_reference_or_none(tmp_path / "a.wav", tmp_path / "b.wav", tmp_path / "c.wav")
    assert out is None
