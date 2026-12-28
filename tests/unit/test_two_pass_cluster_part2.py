"""Cluster-gate coverage: folder reuse, tape length, and the defect tie-break."""

from pathlib import Path

import numpy as np
import pytest

from modules import two_pass_cluster as tpc
from modules.ear import defect_residual, judge
from tests.unit.test_two_pass import RATE, _scene, _wav
from tests.unit.test_two_pass_cluster import _member, _tape, _verdict

pytestmark = pytest.mark.usefixtures("renders_by_name")


@pytest.fixture(autouse=True)
def _padded_clusters(monkeypatch):
    """The group renders' path: a short cluster is padded to the ear's window and judged."""
    monkeypatch.setattr(tpc.cfg, "TWO_PASS_REGION_SELECT", False)
    monkeypatch.setattr(tpc.cfg, "TWO_PASS_JUDGE_OWN_SPAN", False)


def _residual(events, excess):
    kinds = {kind: defect_residual.KindResidual() for kind in defect_residual.KINDS}
    kinds["click"] = defect_residual.KindResidual(excess, events)
    return defect_residual.Residual(kinds)


def test_cluster_folder_is_cleared_before_reuse(tmp_path):
    _tape(tmp_path)
    group = _member(tmp_path, "g", _scene(RATE, 3 * RATE), {"quiet": 0.5})
    first = tpc.cluster_folder([group])
    (first / "stale.wav").write_bytes(b"old")
    second = tpc.cluster_folder([group])
    assert first == second
    assert not (second / "stale.wav").exists()


def test_tape_frames_follow_the_scene_rate(tmp_path):
    wav = _wav(tmp_path / "t.wav", np.zeros(2 * RATE), RATE)
    doubled = _wav(tmp_path / "d.wav", np.zeros(4 * RATE), 2 * RATE)
    assert tpc.tape_frames(wav, RATE) == 2 * RATE
    assert tpc.tape_frames(doubled, RATE) == 2 * RATE


def test_cluster_defect_gate_breaks_a_ranking_tie(tmp_path, monkeypatch):
    original, incumbent = _tape(tmp_path)
    group = _member(tmp_path, "g", _scene(RATE, 3 * RATE), {"cathar": 0.5})
    group.number = 3
    monkeypatch.setattr(defect_residual.cfg, "TWO_PASS_GATE_DEFECTS", True)
    monkeypatch.setattr(judge, "judge", lambda *_a: _verdict(1.0))
    monkeypatch.setattr(
        defect_residual,
        "read_many",
        lambda *_a: {"incumbent": _residual(1, 10.0), "cathar": _residual(0, 0.0)},
    )
    assert tpc.judge_cluster([group], [group.renders["cathar"]], original, incumbent.path, RATE) == "cathar"


def test_cluster_defect_gate_keeps_the_incumbent_without_a_repair(tmp_path, monkeypatch):
    original, incumbent = _tape(tmp_path)
    group = _member(tmp_path, "g", _scene(RATE, 3 * RATE), {"cathar": 0.5})
    monkeypatch.setattr(defect_residual.cfg, "TWO_PASS_GATE_DEFECTS", True)
    monkeypatch.setattr(judge, "judge", lambda *_a: _verdict(1.0))
    monkeypatch.setattr(
        defect_residual,
        "read_many",
        lambda *_a: {"incumbent": _residual(1, 10.0), "cathar": _residual(1, 10.0)},
    )
    assert tpc.judge_cluster([group], [group.renders["cathar"]], original, incumbent.path, RATE) == "incumbent"


def test_cluster_ranking_win_skips_the_defect_pick(tmp_path, monkeypatch):
    original, incumbent = _tape(tmp_path)
    group = _member(tmp_path, "g", _scene(RATE, 3 * RATE), {"cathar": 0.5})
    values = {"incumbent": 2.0, "cathar": 0.2}
    monkeypatch.setattr(defect_residual.cfg, "TWO_PASS_GATE_DEFECTS", True)
    monkeypatch.setattr(judge, "judge", lambda _s, render: _verdict(values[Path(render).stem]))
    monkeypatch.setattr(
        defect_residual,
        "read_many",
        lambda *_a: {"incumbent": _residual(1, 10.0), "cathar": _residual(1, 10.0)},
    )
    assert tpc.judge_cluster([group], [group.renders["cathar"]], original, incumbent.path, RATE) == "cathar"


def test_a_missing_cluster_render_lends_the_incumbent_span(tmp_path, monkeypatch):
    original, incumbent = _tape(tmp_path)
    first = _member(tmp_path, "a", _scene(5 * RATE, 9 * RATE), {"cathar": 0.5})
    second = _member(tmp_path, "b", _scene(25 * RATE, 29 * RATE), {"auto_pure_linear": 1.0})
    seen = []

    def scores(_source, files, _defect_map):
        seen.append(sorted(files))
        return {name: _residual(0, 0.0) for name in files}

    monkeypatch.setattr(defect_residual.cfg, "TWO_PASS_GATE_DEFECTS", True)
    monkeypatch.setattr(judge, "judge", lambda *_a: _verdict(1.0))
    monkeypatch.setattr(defect_residual, "read_many", scores)
    spans = [first.renders["cathar"], second.renders["auto_pure_linear"]]
    tpc.judge_cluster([first, second], spans, original, incumbent.path, RATE)
    assert seen[1] == ["auto_pure_linear", "cathar", "incumbent"]
