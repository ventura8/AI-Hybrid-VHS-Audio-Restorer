"""Pass 1's BOCPD segmenter (`two_pass_segmenter: bocpd`, `modules/vhs_segments.py`) on synthetic rows."""

import numpy as np
import pytest
import soundfile as sf

from modules import config
from modules import vhs_analysis as va
from modules import vhs_segments as vs

RATE = 22050
NAMES = ["floor", "floor", "hum_db", "route", "route", "route"]


def _rows(levels, length=400, seed=0, noise=0.1):
    rng = np.random.default_rng(seed)
    blocks = [np.tile(np.asarray(level, dtype=float), (length, 1)) for level in levels]
    x = np.concatenate(blocks)
    return x + noise * rng.standard_normal(x.shape)


@pytest.mark.parametrize("seed", range(5))
def test_steps_are_found_at_their_rows(seed):
    x = _rows([[0, 0, 0, 1, 0, 0], [2, 2, 0, 1, 0, 0], [2, 2, 3, 1, 0, 0]], seed=seed)
    cuts = vs.bocpd_cuts(x, NAMES, 20, 6000)
    assert [kind for _row, kind in cuts] == [vs.RECORDING, vs.RECORDING]
    assert [row for row, _kind in cuts] == pytest.approx([400, 800], abs=3)


def test_a_programme_step_is_named_programme():
    x = _rows([[0, 0, 0, 2, 0, 0], [0, 0, 0, 0, 2, 0]])
    assert [kind for _row, kind in vs.bocpd_cuts(x, NAMES, 20)] == [vs.PROGRAMME]


@pytest.mark.parametrize("seed", range(5))
def test_stationary_rows_never_cut(seed):
    x = _rows([[0, 0, 0, 1, 0, 0]], length=1500, seed=seed, noise=0.3)
    assert not vs.bocpd_cuts(x, NAMES, 20, 6000)


def test_a_step_under_a_unit_does_not_cut():
    x = _rows([[0, 0, 0, 1, 0, 0], [0.6, 0.6, 0, 1, 0, 0]], noise=0.02)
    assert not vs.bocpd_cuts(x, NAMES, 20)


def test_a_short_run_does_not_cut():
    x = _rows([[0, 0, 0, 1, 0, 0]], length=600)
    x[300:305, :2] += 4.0
    assert not vs.bocpd_cuts(x, NAMES, 20)


def test_run_starts_follow_the_step():
    starts = vs.map_run_starts(_rows([[0] * 6, [3] * 6], length=200))
    assert starts[150] == 0
    assert starts[-1] == pytest.approx(200, abs=2)


def test_spaced_keeps_the_first_of_close_rows():
    assert vs._spaced([10, 15, 40, 41, 90], 20) == [10, 40, 90]


def test_noise_var_has_a_floor():
    assert np.all(vs._noise_var(np.zeros((50, 3))) == vs.BOCPD_MIN_VAR)


def _speech(seconds, rng):
    t = np.arange(int(seconds * RATE)) / RATE
    envelope = np.maximum(0.0, np.sin(2 * np.pi * 2.5 * t + rng.uniform(0, 6)))
    phase = 2 * np.pi * np.cumsum(150 + 30 * np.sin(2 * np.pi * 0.7 * t)) / RATE
    return 0.15 * envelope * sum(np.sin(k * phase) / k for k in range(1, 10))


def _analysis(tmp_path, mono):
    sf.write(str(tmp_path / "tape.wav"), np.stack([mono, mono], axis=1).astype(np.float32), RATE, subtype="FLOAT")
    return va.read(tmp_path / "tape.wav")


def test_a_new_recording_is_cut_near_its_seam(tmp_path):
    rng = np.random.default_rng(0)
    n = 20 * RATE
    hum = 0.02 * np.sin(2 * np.pi * 50 * np.arange(n) / RATE)
    mono = np.concatenate([_speech(20, rng) + 0.001 * rng.standard_normal(n), _speech(20, rng) + 0.03 * rng.standard_normal(n) + hum])
    segmentation = vs.segment(_analysis(tmp_path, mono), searcher=(vs.BOCPD, 6000))
    assert [scene.reason for scene in segmentation.scenes] == [vs.START, vs.RECORDING]
    assert segmentation.scenes[1].start / RATE == pytest.approx(20.0, abs=1.5)


def test_steady_hiss_never_cuts_a_tape(tmp_path):
    rng = np.random.default_rng(100)
    mono = _speech(40, rng) + 0.005 * rng.standard_normal(40 * RATE)
    assert len(vs.segment(_analysis(tmp_path, mono), searcher=(vs.BOCPD, 6000)).scenes) == 1


def test_the_key_defaults_to_pelt_and_refuses_unknown_values():
    assert config.TWO_PASS_SEGMENTER == "pelt"
    assert config.TWO_PASS_BOCPD_LAMBDA == pytest.approx(6000.0)
    assert config._normalize_two_pass_segmenter("BOCPD") == "bocpd"
    assert config._normalize_two_pass_segmenter("nope") == "pelt"
