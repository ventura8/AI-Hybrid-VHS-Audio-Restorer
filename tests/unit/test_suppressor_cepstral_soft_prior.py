"""The cepstral soft prior (`suppress_cepstral_soft_prior`): under cepstral smoothing, the decision-directed a priori SNR
kept in the soft programme's cells, so the soft programme's highs are no longer thinned, while the musical-noise cut on
hiss alone stays; off, or without the cepstral upgrade, every output keeps its bytes and its name."""

import numpy as np
import soundfile as sf

from modules import reference_suppress, spectral_suppress, suppressor_gain
from tests.unit.test_restoration_quality_hiss_floor import RATE, capture
from tests.unit.test_restoration_quality_hiss_kept_soft import read
from tests.unit.test_suppressor_gain import SETTINGS, _musical_noise, _noise_frames, _patch, _run, _speech_in_hiss


def _prior(monkeypatch, value):
    monkeypatch.setattr(suppressor_gain, "SUPPRESS_CEPSTRAL_SOFT_PRIOR", value)


def test_the_prior_off_keeps_the_cepstral_bytes_and_name(tmp_path, monkeypatch):
    _prior(monkeypatch, False)
    plain, plain_path = _run(tmp_path, monkeypatch, "cepstral", cepstral_smoothing=True)
    _patch(monkeypatch, cepstral_smoothing=True)
    assert suppressor_gain.SOFT_PRIOR not in suppressor_gain.with_upgrades(SETTINGS)
    _prior(monkeypatch, True)
    raised, raised_path = _run(tmp_path, monkeypatch, "raised", cepstral_smoothing=True)
    assert raised_path.name != plain_path.name
    assert not np.array_equal(plain, raised)


def test_the_prior_does_not_enter_without_the_cepstral_upgrade(monkeypatch):
    _prior(monkeypatch, True)
    _patch(monkeypatch, omlsa_gain=True)
    assert suppressor_gain.SOFT_PRIOR not in suppressor_gain.with_upgrades(SETTINGS)
    _patch(monkeypatch)
    assert suppressor_gain.with_upgrades(SETTINGS) == SETTINGS


def test_the_prior_only_raises_the_cepstral_snr():
    prior = suppressor_gain.SoftPrior(np.ones(4), RATE)
    prior.weights = iter([np.array([0.0, 1.0, 0.5, 1.0])])
    raised = prior.raise_prior(np.array([1.0, 1.0, 1.0, 5.0]), np.array([9.0, 9.0, 9.0, 2.0]))
    assert np.allclose(raised, [1.0, 9.0, 5.0, 5.0])


def _soft_reading(tmp_path, monkeypatch, name, prior, **flags):
    _patch(monkeypatch, **flags)
    _prior(monkeypatch, prior)
    source = tmp_path / "voice.wav"
    if not source.exists():
        sf.write(str(source), capture()[2].astype(np.float32), RATE, subtype="FLOAT")
    out = reference_suppress.suppress(source, source, tmp_path / name, dict(SETTINGS))
    return read(sf.read(str(out), dtype="float64")[0])


def test_the_soft_programme_is_no_longer_thinned(tmp_path, monkeypatch):
    """Ear v4's soft reading on the synthetic voice in tape hiss: the shipped estimator -0.79 dB. Before the c(0)
    correction cepstral smoothing read -0.86 (the soft prior -0.64); with it -0.57 (the soft prior -0.49)."""
    shipped = _soft_reading(tmp_path, monkeypatch, "shipped", False)
    cepstral = _soft_reading(tmp_path, monkeypatch, "cepstral", False, cepstral_smoothing=True)
    raised = _soft_reading(tmp_path, monkeypatch, "raised", True, cepstral_smoothing=True)
    assert cepstral > shipped
    assert raised > cepstral
    assert raised >= shipped


def test_the_musical_noise_cut_on_hiss_alone_stays(tmp_path, monkeypatch):
    _samples, quiet = _speech_in_hiss()
    frames = _noise_frames(quiet)
    _prior(monkeypatch, False)
    plain, _path = _run(tmp_path, monkeypatch, "dd")
    cepstral, _path = _run(tmp_path, monkeypatch, "cepstral", cepstral_smoothing=True)
    _prior(monkeypatch, True)
    raised, _path = _run(tmp_path, monkeypatch, "raised", cepstral_smoothing=True)
    assert _musical_noise(raised, frames) < 0.8 * _musical_noise(plain, frames)
    assert _musical_noise(raised, frames) <= 1.05 * _musical_noise(cepstral, frames)


def _blocked(tmp_path, monkeypatch, size, prior):
    """The suppressor's output on the voice in hiss under cepstral smoothing, its frames streamed `size` a block."""
    monkeypatch.setattr(spectral_suppress, "BLOCK_FRAMES", size)
    out, _path = _run(tmp_path, monkeypatch, f"blocks_{size}_{prior}", cepstral_smoothing=True)
    return out


def test_the_prior_does_not_depend_on_the_block_size(tmp_path, monkeypatch):
    _prior(monkeypatch, True)
    whole = _blocked(tmp_path, monkeypatch, 1000, True)
    for size in (64, 256):
        np.testing.assert_array_equal(_blocked(tmp_path, monkeypatch, size, True), whole)


def test_the_prior_off_does_not_depend_on_the_block_size(tmp_path, monkeypatch):
    _prior(monkeypatch, False)
    whole = _blocked(tmp_path, monkeypatch, 1000, False)
    np.testing.assert_array_equal(_blocked(tmp_path, monkeypatch, 64, False), whole)
