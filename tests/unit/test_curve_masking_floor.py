"""The control curves' gain floor and the masking floor compose per bin and frame (review finding 15)."""

import functools

import numpy as np

from modules import control_curves, reference_suppress, suppressor_gain
from modules.blend_weights import FRAME
from tests.unit.test_hiss_floor import _hiss, _write

BINS = FRAME // 2 + 1


def _tracked(tmp_path, curve_db):
    source = _write(tmp_path / "source.wav", _hiss(1.0))
    upgraded = functools.partial(suppressor_gain.UpgradedSuppressor, upgrades=frozenset({suppressor_gain.MASKING}), reference_wav=source)
    frames = len(curve_db)
    plan = reference_suppress.FramePlan(
        np.ones(frames), np.zeros(frames, dtype=int), np.ones((1, BINS)), {"gain_floor_db": np.asarray(curve_db)}
    )
    return reference_suppress.tracked_suppressor(upgraded, np.ones(BINS), (1.0, -20.0, 0.96), (0.0, None), plan)


def test_the_floor_is_the_larger_of_the_curve_and_the_masking_floor(tmp_path, monkeypatch):
    monkeypatch.setattr(suppressor_gain.spectral_suppress, "lsa_gain", lambda gamma, _xi: np.zeros_like(gamma))
    suppressor = _tracked(tmp_path, [-30.0, -6.0])
    masking = np.where(np.arange(BINS) % 2, 0.6, 0.0)
    suppressor.floors = iter([masking, masking])
    for curve_db in (-30.0, -6.0):
        gain = suppressor._gain(np.ones(BINS))
        np.testing.assert_allclose(gain, np.maximum(masking, 10.0 ** (curve_db / 20.0)))


def test_a_constant_floor_reads_the_masking_floor_as_before(tmp_path):
    """max(G_min, rows with no gain floor) is the rows read with G_min, bit for bit."""
    suppressor = _tracked(tmp_path, [-20.0])
    powers = np.random.default_rng(4).uniform(1e-4, 50.0, size=(6, BINS))
    gain_min = 10.0 ** (-20.0 / 20.0)
    bare = suppressor.masking.rows(powers)
    suppressor.masking.history = tuple(np.zeros_like(part) for part in suppressor.masking.history)
    suppressor.masking.gain_min = gain_min
    assert np.array_equal(np.maximum(bare, gain_min), suppressor.masking.rows(powers))


def test_the_table_offset_reaches_the_floor_curve(monkeypatch):
    class Timeline:
        count = 4

        def routes(self):
            return ["apl"] * 4

    monkeypatch.setattr(control_curves, "audibility_classes", lambda _timeline: np.asarray(["audible"] * 4))
    monkeypatch.setattr(control_curves, "_rows_of", lambda _seconds, _timeline: 1)
    table = {("apl", "audible"): {"gain_floor_db": 4.0}}
    curves = control_curves.suppressor_curves(Timeline(), [0, 3], {"noise_bias": 1.0, "gain_floor_db": -20.0}, table)
    assert curves["noise_bias"] is None
    np.testing.assert_array_equal(curves["gain_floor_db"], [-16.0, -16.0])
