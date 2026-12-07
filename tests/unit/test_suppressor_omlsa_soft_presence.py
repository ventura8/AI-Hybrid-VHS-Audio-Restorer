"""The OM-LSA soft presence (`suppress_omlsa_soft_presence`): under the OM-LSA gain, the speech presence kept at 1 in the
soft programme's cells, so the soft programme's highs are no longer thinned, while the hiss removal stays; off, or
without the OM-LSA upgrade, every output keeps its bytes and its name."""

import numpy as np
import soundfile as sf

from modules import reference_suppress, suppressor_gain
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
    """Ear v4's soft reading on the synthetic voice in tape hiss (values in docs/configuration.md)."""
    shipped = _soft_reading(tmp_path, monkeypatch, "shipped", False)
    omlsa = _soft_reading(tmp_path, monkeypatch, "omlsa", False, omlsa_gain=True)
    raised = _soft_reading(tmp_path, monkeypatch, "raised", True, omlsa_gain=True)
    assert omlsa < shipped - 0.05
    assert raised > omlsa + 0.1
    assert raised >= shipped - 0.05
    assert raised >= omlsa + 0.15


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
