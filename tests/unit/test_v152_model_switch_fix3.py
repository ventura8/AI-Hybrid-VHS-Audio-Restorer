"""Model switch review fixes 3: the alternate's model stamp and the whole-file check reading the shipped blend."""

import types
from pathlib import Path

import numpy as np
import soundfile as sf

from modules import two_pass, two_pass_group_presets, two_pass_switch, two_pass_whole_gate
from tests.unit.test_two_pass import RATE, _scene, _wav

switch, group_presets = two_pass_switch, two_pass_group_presets
MODEL = {"neural_model_switch": "deepfilternet3"}


def _alternate_stamps(tmp_path, monkeypatch, overrides, marks):
    """The stamps `_render_alternate` gives the same alternate under each model stamp of `marks`."""
    source = _wav(tmp_path / "s.wav", np.zeros(4410))
    stamps = []
    monkeypatch.setattr(switch, "fresh_dir", lambda where, stamp: stamps.append(stamp) or where)
    fake = types.SimpleNamespace(_unfinished_cleared=lambda where, _read: where, _scan=lambda *_a: {}, render=lambda *_a: "out")
    monkeypatch.setattr(switch, "_tp", lambda: fake)
    monkeypatch.setattr(switch.presets, "write_overlay", lambda *_a: None)
    monkeypatch.setattr(switch.presets, "run_child", lambda *_a: "out")
    incumbent = types.SimpleNamespace(engine="auto_pure_linear", strategy={})
    for mark in marks:
        monkeypatch.setattr(group_presets, "model_code_stamp", lambda _model, mark=mark: mark)
        switch._render_alternate(source, tmp_path / "region_x", incumbent, ("auto_pure_linear", overrides, 1.0))
    return stamps


def test_a_changed_model_stamp_invalidates_the_alternate(tmp_path, monkeypatch):
    stamps = _alternate_stamps(tmp_path, monkeypatch, MODEL, ("weightsA", "weightsB", "weightsB"))
    assert stamps[0] != stamps[1]
    assert stamps[1] == stamps[2]


def test_an_alternate_without_a_model_keeps_its_stamp(tmp_path, monkeypatch):
    stamps = _alternate_stamps(tmp_path, monkeypatch, {}, ("weightsA", "weightsB"))
    expected = switch.fingerprint("auto_pure_linear", {}, {}, 4410, 1.0, switch.config_digest({}))
    assert stamps == [expected, expected]


def _tape(tmp_path):
    """A 4 s tape in two groups: G1 (0-2 s) holds a `switch_` render, G2 (2-4 s) keeps the incumbent."""
    tone = 0.2 * np.sin(np.arange(4 * RATE) / 5.0)
    original = _wav(tmp_path / "orig.wav", tone)
    incumbent = two_pass.Incumbent(_wav(tmp_path / "inc.wav", 0.9 * tone), {}, original=original)
    name = "switch_apl_uvr"
    first = two_pass.Group((0,), [_scene(0, 2 * RATE)], pieces=[(0, 2 * RATE, 0)], engine=two_pass.INCUMBENT, source=tmp_path / "g1.wav")
    first.renders = {
        name: _wav(tmp_path / "sw.wav", 0.5 * tone[: 2 * RATE]),
        two_pass.INCUMBENT: _wav(tmp_path / "i1.wav", 0.9 * tone[: 2 * RATE]),
    }
    first.blended.add(name)
    second = two_pass.Group((1,), [_scene(2 * RATE, 4 * RATE)], pieces=[(2 * RATE, 4 * RATE, 2 * RATE)], engine=two_pass.INCUMBENT)
    second.renders = {two_pass.INCUMBENT: incumbent.path}
    return incumbent, first, second, name


def test_the_whole_file_check_judges_the_blend_that_ships(tmp_path, monkeypatch):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_MODEL_SWITCH", True)
    incumbent, first, second, name = _tape(tmp_path)
    span = first.renders[two_pass.INCUMBENT]
    judged = two_pass_whole_gate.stitch_into(first, name, span, incumbent, RATE)
    first.engine, first.gain = name, two_pass.level_gain(span, first.renders[name])
    ship_dir = tmp_path / "ship"
    ship_dir.mkdir()
    shipped = two_pass._restored([first, second], incumbent, incumbent.original, ship_dir, RATE)
    assert Path(shipped).name == "blended.wav"
    assert Path(judged).name == f"whole_{name}.wav"
    np.testing.assert_array_equal(sf.read(str(judged))[0], sf.read(str(shipped))[0])


def test_a_plain_engine_pick_is_still_stitched(tmp_path, monkeypatch):
    incumbent, first, _second, _name = _tape(tmp_path)
    first.renders["cathar"] = first.renders.pop("switch_apl_uvr")
    monkeypatch.setattr(two_pass.two_pass_switch.region_blend, "blend", lambda *_a: (_ for _ in ()).throw(AssertionError("blended")))
    judged = two_pass_whole_gate.stitch_into(first, "cathar", first.renders[two_pass.INCUMBENT], incumbent, RATE)
    assert Path(judged).name == "whole_cathar.wav"
    assert not (tmp_path / "whole_cathar_base.wav").exists()
