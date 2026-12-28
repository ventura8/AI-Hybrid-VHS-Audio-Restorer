"""The OM-LSA soft presence (`suppress_omlsa_soft_presence`): under the OM-LSA gain, the speech presence kept at 1 in the
soft programme's cells, so the soft programme's highs are no longer thinned, while the hiss removal stays; off, or
without the OM-LSA upgrade, every output keeps its bytes and its name."""

import numpy as np
import soundfile as sf

from modules import reference_suppress, spectral_suppress, suppressor_gain
from tests.unit.test_restoration_quality_hiss_floor import RATE, capture
from tests.unit.test_restoration_quality_hiss_kept_soft import read
from tests.unit.test_suppressor_gain import SETTINGS, _patch, _run, _speech_in_hiss


def _presence(monkeypatch, value):
    monkeypatch.setattr(suppressor_gain, "SUPPRESS_OMLSA_SOFT_PRESENCE", value)


def test_the_presence_off_keeps_the_omlsa_bytes_and_name(tmp_path, monkeypatch):
    _presence(monkeypatch, False)
    plain, plain_path = _run(tmp_path, monkeypatch, "omlsa", omlsa_gain=True)
    _patch(monkeypatch, omlsa_gain=True)
    assert suppressor_gain.SOFT_PRESENCE not in suppressor_gain.with_upgrades(SETTINGS)
    _presence(monkeypatch, True)
    raised, raised_path = _run(tmp_path, monkeypatch, "raised", omlsa_gain=True)
    assert raised_path.name != plain_path.name
    assert not np.array_equal(plain, raised)


def test_the_presence_does_not_enter_without_the_omlsa_upgrade(monkeypatch):
    _presence(monkeypatch, True)
    _patch(monkeypatch, cepstral_smoothing=True)
    assert suppressor_gain.SOFT_PRESENCE not in suppressor_gain.with_upgrades(SETTINGS)
    _patch(monkeypatch)
    assert suppressor_gain.with_upgrades(SETTINGS) == SETTINGS


def test_the_presence_is_only_raised():
    reader = suppressor_gain.SoftPresence(np.ones(4), RATE)
    reader.weights = iter([np.array([0.0, 1.0, 0.5, 1.0])])
    raised = reader.raise_presence(np.array([0.2, 0.2, 0.2, 1.0]))
    assert np.allclose(raised, [0.2, 1.0, 0.6, 1.0])


def test_a_lagging_prior_reads_absent():
    """The mechanism: a cell whose a priori SNR the fed-back gain held near its floor (xi 0.05) while the frame already
    stands 8 dB over the print (gamma 6.5) reads an absence at Q_MAX and a presence under 0.5, so OM-LSA pulls it most
    of the way to G_min; once xi has caught up the presence is 1."""
    estimator = suppressor_gain.AbsenceEstimator(RATE)
    lagging = np.full(1025, 0.05)
    estimator.update(lagging)
    absence = estimator.current(len(lagging))
    assert np.all(absence[100:900] == suppressor_gain.Q_MAX)
    assert np.all(suppressor_gain.presence_probability(np.full(1025, 6.5), lagging, absence) < 0.5)
    caught_up = np.full(1025, 5.5)
    estimator = suppressor_gain.AbsenceEstimator(RATE)
    estimator.update(caught_up)
    assert np.allclose(suppressor_gain.presence_probability(np.full(1025, 6.5), caught_up, estimator.current(1025))[100:900], 1.0)


def test_the_weights_are_held_in_time():
    reader = suppressor_gain.SoftPresence(np.ones(1025), RATE)
    reference = np.full((20, 1, 1025), 1e-6, dtype=np.complex128)
    reference[10, 0, 600:700] = 100.0
    reference[9:12, 0, 599:701] = 100.0
    reader.read_block(reference)
    weights = np.array(list(reader.weights))
    assert np.all(weights[6:15, 650] == 1.0)
    assert weights[0, 650] == 0.0
    assert np.all(weights[:, 10] == 0.0)


def _soft_reading(tmp_path, monkeypatch, name, presence, **flags):
    _patch(monkeypatch, **flags)
    _presence(monkeypatch, presence)
    source = tmp_path / "voice.wav"
    if not source.exists():
        sf.write(str(source), capture()[2].astype(np.float32), RATE, subtype="FLOAT")
    out = reference_suppress.suppress(source, source, tmp_path / name, dict(SETTINGS))
    return read(sf.read(str(out), dtype="float64")[0])


def test_the_soft_programme_is_no_longer_thinned(tmp_path, monkeypatch):
    """Ear v4's soft reading on the synthetic voice in tape hiss (values in docs/configuration.md). With the prior read
    on G_H1 (Cohen 2001) OM-LSA thins the soft programme 0.03 dB past the shipped estimator (-0.82 against -0.79; it was
    -1.00 on the final gain), and the presence raises it 0.03 dB."""
    shipped = _soft_reading(tmp_path, monkeypatch, "shipped", False)
    omlsa = _soft_reading(tmp_path, monkeypatch, "omlsa", False, omlsa_gain=True)
    raised = _soft_reading(tmp_path, monkeypatch, "raised", True, omlsa_gain=True)
    assert omlsa > shipped - 0.05
    assert raised > omlsa
    assert raised >= shipped - 0.05


def _hiss_left_db(samples, quiet):
    return 10.0 * np.log10(np.mean(samples[quiet[: len(samples)]] ** 2))


def test_the_hiss_removal_stays(tmp_path, monkeypatch):
    _samples, quiet = _speech_in_hiss()
    _presence(monkeypatch, False)
    plain, _path = _run(tmp_path, monkeypatch, "dd")
    omlsa, _path = _run(tmp_path, monkeypatch, "omlsa", omlsa_gain=True)
    _presence(monkeypatch, True)
    raised, _path = _run(tmp_path, monkeypatch, "raised", omlsa_gain=True)
    assert _hiss_left_db(omlsa, quiet) < _hiss_left_db(plain, quiet) - 1.5
    assert _hiss_left_db(raised, quiet) <= _hiss_left_db(omlsa, quiet) + 0.1


def _block_weights(path, noise, size):
    """The soft presence's weights for every frame of `path`, its reference read `size` frames a block."""
    reader = suppressor_gain.SoftPresence(noise, RATE, path)
    rows = []
    with sf.SoundFile(str(path)) as handle:
        count = spectral_suppress._frame_count(handle.frames)
        for first in range(0, count, size):
            last = min(first + size, count)
            reader.seek(first)
            reader.read_block(spectral_suppress._spectra(spectral_suppress._read_frames(handle, first, last, handle.frames)))
            rows.extend(reader.weights)
    return np.array(rows)


def test_the_held_weights_do_not_depend_on_the_block_size(tmp_path):
    rng = np.random.default_rng(7)
    samples = rng.normal(0.0, 1e-3, RATE // 2)
    tone = 0.05 * np.sin(2 * np.pi * 3000.0 * np.arange(len(samples)) / RATE)
    for start in (3000, 9000, 15500):
        burst = slice(start, start + 1200)
        samples[burst] += tone[burst]
    path = tmp_path / "bursts.wav"
    sf.write(str(path), samples.astype(np.float32), RATE, subtype="FLOAT")
    noise = np.full(spectral_suppress.FRAME // 2 + 1, np.mean(np.abs(np.fft.rfft(samples[:512] * np.hanning(512))) ** 2))
    whole = _block_weights(path, noise, 1 << 20)
    assert whole.max() == 1.0
    assert whole.min() == 0.0
    for size in (1, 7):
        np.testing.assert_array_equal(_block_weights(path, noise, size), whole)


def test_the_suppressor_tells_the_presence_where_its_block_starts(tmp_path):
    path = tmp_path / "quiet.wav"
    sf.write(str(path), np.zeros(4096, dtype=np.float32), RATE, subtype="FLOAT")
    suppressor = suppressor_gain.UpgradedSuppressor(
        np.ones(1025), 1.0, -20.0, 0.98, upgrades=(suppressor_gain.OMLSA,), reference_wav=path, soft_presence=True
    )
    suppressor.seek(5)
    assert suppressor.soft_presence.first == 5


def test_a_restored_file_longer_than_its_reference_reads_every_weight(tmp_path):
    path = tmp_path / "short.wav"
    sf.write(str(path), np.random.default_rng(5).normal(0.0, 1e-3, 4096).astype(np.float32), RATE, subtype="FLOAT")
    reader = suppressor_gain.SoftPresence(np.ones(spectral_suppress.FRAME // 2 + 1), RATE, path)
    with sf.SoundFile(str(path)) as handle:
        count = spectral_suppress._frame_count(handle.frames)
    # The restored file's last block runs three frames past the reference's end.
    block = np.zeros((count + 3, 1, spectral_suppress.FRAME // 2 + 1), dtype=complex)
    reader.seek(0)
    reader.read_block(block)
    weights = [reader.raise_presence(np.zeros(spectral_suppress.FRAME // 2 + 1)) for _ in range(len(block))]
    assert len(weights) == count + 3
    reader.seek(count + 3)
    reader.read_block(block[:2])
    assert len(list(reader.weights)) == 2


def test_a_block_past_the_reference_and_its_context_reads_silence(tmp_path):
    # A reference 250 frames long and a restored file 260 frames long: the last block starts past the context.
    path = tmp_path / "reference.wav"
    samples = np.random.default_rng(11).normal(0.0, 1e-3, 249 * spectral_suppress.HOP).astype(np.float32)
    sf.write(str(path), samples, RATE, subtype="FLOAT")
    with sf.SoundFile(str(path)) as handle:
        assert spectral_suppress._frame_count(handle.frames) == 250
    bins = spectral_suppress.FRAME // 2 + 1
    reader = suppressor_gain.SoftPresence(np.ones(bins), RATE, path)
    first = 250 + suppressor_gain.SOFT_PRESENCE_CONTEXT + 1
    assert first < 260
    reader.seek(first)
    reader.read_block(np.zeros((260 - first, 1, bins), dtype=complex))
    weights = list(reader.weights)
    assert len(weights) == 260 - first
    assert all(not np.any(row) for row in weights)
