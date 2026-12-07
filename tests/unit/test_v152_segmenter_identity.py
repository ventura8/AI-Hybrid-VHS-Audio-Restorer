"""Byte identity of pass 1's scenes with `two_pass_segmenter: pelt` (the default) against v1.5.1's search."""

import numpy as np
import pytest
import soundfile as sf

from modules import vhs_analysis as va
from modules import vhs_segments as vs

RATE = 22050


def _v151_change_points(analysis, min_scene_s=vs.MIN_SCENE_S):
    """v1.5.1's `change_points`, verbatim."""
    x, names = vs.feature_track(analysis)
    if len(x) < 2:
        return []
    penalty = vs.BIC_WEIGHT * x.shape[1] * np.log(len(x))
    cuts = []
    vs._split(x, 0, (names, vs._rows_of(min_scene_s, analysis), penalty), cuts)
    fine, _names = vs.feature_track(analysis, vs.FINE_SMOOTH_S)
    level, reach, span = analysis.rows["level_db"], vs._rows_of(vs.SNAP_S, analysis), vs._rows_of(vs.REFINE_S, analysis)
    snapped = sorted((vs._snap(vs._refine(row, vs._of_kind(fine, names, kind), span), level, reach), kind) for row, kind in cuts)
    local = (vs._rows_of(vs.LOCAL_S, analysis), vs._rows_of(vs.LOCAL_SKIP_S, analysis))
    local_track = vs.feature_track(analysis, vs.LOCAL_S)[0]
    kept = [cut for cut in vs._unique_rows(snapped) if vs._steps_locally(local_track, names, cut, local)]
    kept = vs._long_programme(kept, len(x), vs._rows_of(vs.MIN_PROGRAMME_SCENE_S, analysis))
    return vs.merge_transitions(kept, x, vs._rows_of(vs.TRANSITION_S, analysis))


def _tape(tmp_path, seed):
    rng = np.random.default_rng(seed)
    n = 15 * RATE
    parts = [0.001 * rng.standard_normal(n), 0.03 * rng.standard_normal(n), 0.001 * rng.standard_normal(n)]
    parts[1] += 0.02 * np.sin(2 * np.pi * 50 * np.arange(n) / RATE)
    mono = np.concatenate(parts) + 0.05 * np.sin(2 * np.pi * 220 * np.arange(3 * n) / RATE)
    sf.write(str(tmp_path / "tape.wav"), np.stack([mono, mono], axis=1).astype(np.float32), RATE, subtype="FLOAT")
    return va.read(tmp_path / "tape.wav")


@pytest.mark.parametrize("seed", range(3))
def test_default_cuts_match_v151(tmp_path, seed):
    analysis = _tape(tmp_path, seed)
    expected = _v151_change_points(analysis)
    assert expected
    assert vs.change_points(analysis) == expected
    assert vs.change_points(analysis, vs.MIN_SCENE_S, (vs.PELT, 123.0)) == expected


def test_default_segmentation_json_matches_the_explicit_pelt(tmp_path):
    analysis = _tape(tmp_path, 0)
    assert vs.segment(analysis, vs.MIN_SCENE_S, 2.0).to_json() == vs.segment(analysis, vs.MIN_SCENE_S, 2.0, ("pelt", 6000.0)).to_json()
