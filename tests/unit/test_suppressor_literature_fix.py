"""The suppressor upgrades against their papers: OM-LSA's decision-directed prior reads G_H1 (Cohen 2001), the cepstral
average's log-domain bias is undone so a stationary bin's xi reads its true SNR, and the soft guard's and the soft
prior's weights do not depend on how the blocks are cut."""

import numpy as np
import soundfile as sf

from modules import spectral_suppress, suppressor_gain
from modules.blend_weights import FRAME, HOP

RATE = 44100
BINS = FRAME // 2 + 1


def _reference(tmp_path, seconds=6.0):
    rng = np.random.default_rng(3)
    t = np.arange(int(RATE * seconds)) / RATE
    tone = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 25))
    samples = 0.01 * rng.standard_normal((len(t), 2)) + 0.02 * (tone * ((t % 2) < 1.0))[:, None]
    path = tmp_path / "ref.wav"
    sf.write(str(path), samples, RATE, subtype="FLOAT")
    return path, samples


def _spectra(samples):
    window = np.sqrt(np.hanning(FRAME + 1)[:-1])
    starts = range(0, len(samples) - FRAME, HOP)
    return np.array([np.fft.rfft(samples[slice(s, s + FRAME)].T * window, axis=-1) for s in starts])


def test_the_omlsa_prior_recursion_reads_g_h1(tmp_path):
    path, _ = _reference(tmp_path, 1.0)
    noise = np.ones(BINS)
    sup = suppressor_gain.UpgradedSuppressor(noise, 1.0, -20.0, 0.96, upgrades=frozenset({suppressor_gain.OMLSA}), reference_wav=path)
    power = np.random.default_rng(1).exponential(size=(2, BINS)) * 2.0
    sup._gain(power[0])
    assert not np.allclose(sup.gain_h1, sup.gain)
    gamma = power[1] / noise
    expected = np.maximum(0.96 * sup.gain_h1**2 * sup.gamma + 0.04 * np.maximum(gamma - 1.0, 0.0), spectral_suppress.XI_MIN)
    assert np.allclose(sup._prior(power[1], noise, gamma), expected)


def test_the_omlsa_prior_reads_g_h1_without_the_gain_floor(tmp_path):
    path, _ = _reference(tmp_path, 1.0)
    noise = np.ones(BINS)
    sup = suppressor_gain.UpgradedSuppressor(noise, 1.0, -20.0, 0.96, upgrades=frozenset({suppressor_gain.OMLSA}), reference_wav=path)
    rng = np.random.default_rng(4)
    gamma = rng.exponential(size=BINS) * 4.0
    xi = 10.0 ** rng.uniform(-3.0, 1.0, size=BINS)
    sup._rule(gamma, xi)
    raw = spectral_suppress.lsa_gain(gamma, xi)
    assert np.array_equal(sup.gain_h1, np.minimum(raw, 1.0))
    assert np.min(sup.gain_h1) < sup.floor
    assert np.max(sup.gain_h1) <= 1.0


def test_the_soft_readers_share_one_reference_read_per_block(tmp_path, monkeypatch):
    path, samples = _reference(tmp_path, 2.0)
    spectra = _spectra(samples)
    noise = np.full(BINS, np.mean(np.abs(spectra) ** 2) / 4.0)
    reads = []
    original = suppressor_gain.ReferencePower._context_power
    monkeypatch.setattr(
        suppressor_gain.ReferencePower, "_context_power", lambda self, ref, first: reads.append(first) or original(self, ref, first)
    )
    soft = {"soft_guard": True, "soft_prior": True, "soft_presence": True}
    _blocked(path, spectra, noise, 64, **soft)
    assert reads == list(range(0, len(spectra), 64))


def test_without_omlsa_the_prior_reads_the_final_gain(tmp_path):
    path, _ = _reference(tmp_path, 1.0)
    sup = suppressor_gain.UpgradedSuppressor(np.ones(BINS), 1.0, -20.0, 0.96, upgrades=frozenset(), reference_wav=path)
    sup._gain(np.full(BINS, 3.0))
    assert sup.gain_h1 is None


def _smoothed_xi(snr_db, rng):
    noise = np.ones(BINS)
    smoother = suppressor_gain.CepstralSmoother(RATE)
    power = rng.exponential(size=(1500, BINS)) * (1.0 + 10.0 ** (snr_db / 10.0))
    return np.array([smoother.smooth(np.maximum(p - noise, suppressor_gain.XI_ML_MIN * noise)) for p in power][200:])


def test_the_cepstral_xi_is_unbiased_on_stationary_frames():
    """Where the ML estimate is a plain periodogram (20 dB), the smoothed xi reads its true SNR within 0.5 dB; without
    the c(0) correction it read 2.8 dB low."""
    xi = _smoothed_xi(20.0, np.random.default_rng(1))
    assert abs(10.0 * np.log10(np.median(xi)) - 20.0) < 0.5
    assert abs(10.0 * np.log10(np.mean(xi)) - 20.0) < 0.5


def test_the_c0_correction_is_eulers_constant_on_every_bin(monkeypatch):
    corrected = _smoothed_xi(10.0, np.random.default_rng(2))
    monkeypatch.setattr(suppressor_gain, "EULER_C0", 0.0)
    plain = _smoothed_xi(10.0, np.random.default_rng(2))
    assert np.allclose(corrected / plain, np.exp(np.euler_gamma))


def _blocked(path, spectra, noise, block, **soft):
    upgrades = frozenset({suppressor_gain.CEPSTRAL, suppressor_gain.OMLSA})
    sup = suppressor_gain.UpgradedSuppressor(noise, 1.0, -20.0, 0.96, upgrades=upgrades, reference_wav=path, **soft)
    out = []
    for first in range(0, len(spectra), block):
        sup.seek(first)
        part = spectra[slice(first, first + block)]
        out.append(sup.apply_pair(part, part))
    return np.concatenate(out)


def test_the_soft_guard_and_prior_do_not_depend_on_the_block_size(tmp_path):
    path, samples = _reference(tmp_path)
    spectra = _spectra(samples)
    noise = np.mean(np.abs(_spectra(0.01 * np.random.default_rng(3).standard_normal(samples.shape))) ** 2, axis=(0, 1))
    for soft in ({"soft_guard": True}, {"soft_prior": True}):
        wide = _blocked(path, spectra, noise, 256, **soft)
        narrow = _blocked(path, spectra, noise, 64, **soft)
        assert np.max(np.abs(wide - narrow)) / np.max(np.abs(wide)) < 1e-6


def test_every_key_off_matches_the_shipped_estimator(tmp_path):
    path, samples = _reference(tmp_path, 2.0)
    spectra = _spectra(samples)
    noise = np.full(BINS, np.mean(np.abs(spectra) ** 2) / 4.0)
    shipped = spectral_suppress.ReferenceSuppressor(noise, 1.0, -20.0, 0.96)
    plain = suppressor_gain.UpgradedSuppressor(noise, 1.0, -20.0, 0.96, upgrades=frozenset(), reference_wav=path)
    assert np.array_equal(shipped.apply_pair(spectra, spectra), plain.apply_pair(spectra, spectra))
