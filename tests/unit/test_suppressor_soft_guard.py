"""The soft guard (`reference_suppress_soft_guard`): the shipped gain kept in the soft programme's cells under the
cepstral or OM-LSA upgrade; off, or with neither upgrade, every output keeps its bytes and its name."""

import functools

import numpy as np
import soundfile as sf

from modules import reference_suppress, spectral_suppress, suppressor_gain
from modules.blend_weights import _frame_count, _read_frames
from tests.unit.test_suppressor_gain import SETTINGS, _noise_frames, _patch, _run, _speech_in_hiss, _write


def _guard(monkeypatch, value):
    monkeypatch.setattr(suppressor_gain, "REFERENCE_SUPPRESS_SOFT_GUARD", value)


def _read(path):
    return sf.read(str(path), dtype="float64")[0]


def test_the_guard_with_no_upgrade_keeps_the_shipped_bytes_and_name(tmp_path, monkeypatch):
    _guard(monkeypatch, True)
    out, path = _run(tmp_path, monkeypatch, "guard_only")
    shipped = tmp_path / "shipped.wav"
    spectral_suppress.suppress_by_reference(tmp_path / "source.wav", tmp_path / "source.wav", shipped, **SETTINGS)
    assert np.array_equal(out, _read(shipped))
    assert path == reference_suppress.target_for(tmp_path / "source.wav", tmp_path / "guard_only", SETTINGS)
    assert suppressor_gain.with_upgrades(SETTINGS) == SETTINGS


def test_the_guard_off_keeps_the_upgraded_bytes_and_name(tmp_path, monkeypatch):
    _guard(monkeypatch, False)
    plain, plain_path = _run(tmp_path, monkeypatch, "omlsa", omlsa_gain=True)
    _patch(monkeypatch, omlsa_gain=True)
    assert suppressor_gain.SOFT_GUARD not in suppressor_gain.with_upgrades(SETTINGS)
    _guard(monkeypatch, True)
    guarded, guarded_path = _run(tmp_path, monkeypatch, "guarded", omlsa_gain=True)
    assert guarded_path.name != plain_path.name
    assert not np.array_equal(plain, guarded)
    assert np.sqrt(np.mean(guarded**2)) >= np.sqrt(np.mean(plain**2))


def test_the_guard_does_not_enter_with_the_masking_floor_alone(monkeypatch):
    _guard(monkeypatch, True)
    _patch(monkeypatch, masking_floor=True)
    assert suppressor_gain.SOFT_GUARD not in suppressor_gain.with_upgrades(SETTINGS)
    _patch(monkeypatch, cepstral_smoothing=True)
    assert suppressor_gain.with_upgrades(SETTINGS)[suppressor_gain.SOFT_GUARD] == 1.0


def _estimators(tmp_path, chosen):
    samples, quiet = _speech_in_hiss(seconds=3.0)
    source = _write(tmp_path / "s.wav", samples)
    # The file's own frame grid: the guard reads the reference file around each block, so its frames must be these.
    with sf.SoundFile(str(source)) as handle:
        spectra = spectral_suppress._spectra(_read_frames(handle, 0, _frame_count(handle.frames), handle.frames))
    quiet_frames = _noise_frames(quiet)
    noise = np.mean(np.abs(spectra[slice(1, 1 + len(quiet_frames))][quiet_frames]) ** 2, axis=(0, 1))
    make = functools.partial(suppressor_gain.UpgradedSuppressor, noise, 1.0, -20.0, 0.96, upgrades=chosen, reference_wav=source)
    shipped = spectral_suppress.ReferenceSuppressor(noise, 1.0, -20.0, 0.96).apply_pair(spectra, spectra)
    return spectra, noise, make(), make(soft_guard=True), shipped


def test_the_guard_only_raises_and_keeps_the_shipped_gain_in_soft_cells(tmp_path):
    for chosen in (frozenset({suppressor_gain.OMLSA}), frozenset({suppressor_gain.CEPSTRAL})):
        spectra, noise, plain, guarded, shipped = _estimators(tmp_path, chosen)
        upgraded = np.abs(plain.apply_pair(spectra, spectra))
        kept = np.abs(guarded.apply_pair(spectra, spectra))
        assert np.all(kept >= upgraded - 1e-12)
        band = suppressor_gain.soft_bins(44100)
        full = suppressor_gain.soft_weights(np.mean(np.abs(spectra) ** 2, axis=1), noise, band) >= 1.0
        assert full.any()
        assert np.all(kept[:, 0, :][full] >= np.maximum(upgraded, np.abs(shipped))[:, 0, :][full] - 1e-12)


def test_the_weights_read_hiss_as_zero_and_a_loud_tone_as_one():
    rng = np.random.default_rng(3)
    noise = np.ones(64)
    hiss = rng.exponential(1.0, size=(200, 64))
    assert np.mean(suppressor_gain.soft_weights(hiss, noise)) < 0.01
    tone = hiss.copy()
    tone[:, 20:30] += 100.0
    weights = suppressor_gain.soft_weights(tone, noise)
    assert np.all(weights[:, 21:29] == 1.0)
    assert np.all((weights >= 0.0) & (weights <= 1.0))


def test_the_guard_composes_with_the_tracked_print(tmp_path):
    spectra, noise, _plain, guarded, _shipped = _estimators(tmp_path, frozenset({suppressor_gain.OMLSA}))
    frames = len(spectra)
    plan = reference_suppress.FramePlan(np.ones(frames), np.zeros(frames, dtype=int), [np.ones_like(noise)], {})
    build = functools.partial(
        suppressor_gain.UpgradedSuppressor,
        upgrades=frozenset({suppressor_gain.OMLSA}),
        reference_wav=tmp_path / "s.wav",
        soft_guard=True,
    )
    tracked = reference_suppress.tracked_suppressor(build, noise, (1.0, -20.0, 0.96), (0.0, None), plan)
    assert np.allclose(tracked.apply_pair(spectra, spectra), guarded.apply_pair(spectra, spectra), rtol=0.0, atol=1e-12)


def test_a_one_bin_line_and_a_region_corner_keep_weight_one():
    noise = np.ones(64)
    power = np.full((50, 64), 0.5)
    power[:, 10] = 1000.0
    power[20:30, 40:50] = 1000.0
    weights = suppressor_gain.soft_weights(power, noise)
    assert np.all(weights[1:-1, 10] == 1.0)
    assert weights[20, 40] == 1.0
    assert weights[29, 49] == 1.0
    assert 0.0 < weights[19, 39] < 1.0


def test_the_guard_reads_only_bins_of_one_khz_and_up():
    band = suppressor_gain.soft_bins(44100)
    noise = np.ones(len(band))
    weights = suppressor_gain.soft_weights(np.full((10, len(band)), 1000.0), noise, band)
    assert np.all(weights[:, band] == 1.0)
    assert np.all(weights[:, ~band][:, :-1] == 0.0)
