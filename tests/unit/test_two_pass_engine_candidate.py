"""`two_pass_engine_candidate`: off, a group on the tape's own engine is not rendered with it; the incumbent stands
for it."""

from pathlib import Path

import pytest

from modules import config, two_pass
from tests.unit.test_two_pass import RATE, _scene
from tests.unit.test_two_pass_incumbent import _incumbent_run

pytestmark = pytest.mark.usefixtures("group_engines")


def _decide_setup(monkeypatch, rendered):
    monkeypatch.setattr(two_pass, "_scan", lambda _s, engine: {"mode": engine})
    monkeypatch.setattr(two_pass, "render", lambda _s, _f, engine, _st, *_a: rendered.append(engine) or Path(f"{engine}.wav"))
    monkeypatch.setattr(two_pass, "level_gain", lambda *_a: 0.5)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_ENGINE_PER_SCENE", True)


def _no_ear_pick(*_a):
    raise AssertionError("no ear pick")


def test_off_by_default():
    assert dict(config._BOOL_CONFIG_FIELDS)["two_pass_engine_candidate"] is False


def test_skip_own_renders_nothing_without_the_ear_pick(tmp_path, monkeypatch):
    rendered = []
    _decide_setup(monkeypatch, rendered)
    group = two_pass.Group((0, "speech", False, False), [_scene(0, 5 * RATE)])
    assert two_pass._decide("cathar", group, tmp_path / "s.wav", tmp_path, RATE, "cathar", True)
    assert rendered == []
    assert group.engine == "cathar"
    assert group.renders == {}
    assert group.gain == 1.0


def test_skip_own_renders_only_the_other_engine_for_the_ear_pick(tmp_path, monkeypatch):
    rendered = []
    _decide_setup(monkeypatch, rendered)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_ENGINE_EAR_PICK", True)
    monkeypatch.setattr(two_pass, "_ear_pick", _no_ear_pick)
    group = two_pass.Group((0, "speech", False, False), [_scene(0, 60 * RATE)])
    assert two_pass._decide("auto", group, tmp_path / "s.wav", tmp_path, RATE, "auto_pure_linear", True)
    assert rendered == ["cathar"]
    assert set(group.renders) == {"cathar"}
    assert group.engine == "auto_pure_linear"


def test_skip_own_on_a_cathar_tape_renders_apl_for_the_ear_pick(tmp_path, monkeypatch):
    rendered = []
    _decide_setup(monkeypatch, rendered)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_ENGINE_EAR_PICK", True)
    other = two_pass.Group((0, "speech", False, False), [_scene(0, 60 * RATE)])
    assert two_pass._decide("auto", other, tmp_path / "s.wav", tmp_path, RATE, "cathar", True)
    assert rendered == ["auto_pure_linear"]


def test_skip_own_does_not_apply_to_another_engine(tmp_path, monkeypatch):
    rendered = []
    _decide_setup(monkeypatch, rendered)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_RULE_DAMAGE_CATHAR", True)
    damaged = two_pass.Group((0, "speech", True, False), [_scene(0, 5 * RATE)])
    assert two_pass._decide("auto", damaged, tmp_path / "s.wav", tmp_path, RATE, "auto_pure_linear", True)
    assert rendered == ["cathar"]
    assert damaged.gain == pytest.approx(0.5)


def test_region_select_renders_no_group_as_a_bare_section(tmp_path, monkeypatch):
    rendered = []
    _decide_setup(monkeypatch, rendered)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_RULE_DAMAGE_CATHAR", True)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_REGION_SELECT", True)
    damaged = two_pass.Group((0, "speech", True, False), [_scene(0, 5 * RATE)])
    assert two_pass._decide("auto", damaged, tmp_path / "s.wav", tmp_path, RATE, "auto_pure_linear", True)
    assert rendered == []
    assert damaged.engine == "auto_pure_linear"


def test_off_with_no_other_candidate_keeps_the_incumbent_everywhere(tmp_path, monkeypatch):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_ENGINE_CANDIDATE", False)
    restored, groups = _incumbent_run(tmp_path, monkeypatch, {"incumbent": 2.0, "auto_pure_linear": 0.2})
    assert [g["engine"] for g in groups] == ["incumbent", "incumbent"]
    assert Path(restored).name == "auto_pure_linear.wav"
    assert not (tmp_path / "two_pass" / "group_00" / "auto_pure_linear.wav").exists()


def test_off_with_the_cluster_gate_and_no_candidate_keeps_the_incumbent(tmp_path, monkeypatch):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_ENGINE_CANDIDATE", False)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_CLUSTER_GATE", True)
    _restored, groups = _incumbent_run(tmp_path, monkeypatch, {"incumbent": 2.0, "auto_pure_linear": 0.2})
    assert [g["engine"] for g in groups] == ["incumbent", "incumbent"]


def test_off_lets_a_preset_win_and_stitch(tmp_path, monkeypatch):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_ENGINE_CANDIDATE", False)

    def preset(group, source, folder, _rate):
        group.renders["bright"] = two_pass.render(source, folder, "bright", None)
        group.strategies["bright"] = {"sync_method": "shift"}

    monkeypatch.setattr(two_pass, "add_presets", preset)
    restored, groups = _incumbent_run(tmp_path, monkeypatch, {"incumbent": 2.0, "bright": 0.2})
    assert [g["engine"] for g in groups] == ["bright", "bright"]
    assert Path(restored).name == "stitched.wav"
