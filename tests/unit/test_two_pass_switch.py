"""The model switch and the region choice in pass 2 (`modules/two_pass_switch.py`) on a synthetic 3-scene tape."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from modules import cathar, processing, region_blend, two_pass
from modules import two_pass_presets as presets
from modules import two_pass_switch as switch
from modules.ear import judge
from modules.vhs_segments import Segmentation
from tests.unit.test_two_pass import RATE, _scene, _wav

SECONDS = 30
APL, CATHAR = "auto_pure_linear", "cathar"
SCALE = {APL: 0.9, CATHAR: 0.5, "switch_apl_music": 0.6, "switch_apl_uvr": 0.7, "switch_cathar_speech": 0.4}
SCALE.update({"region_apl_v10_lite": 0.8})
DISTANCE = {"incumbent": 2.0, APL: 2.5, CATHAR: 2.4, "switch_apl_music": 1.9, "switch_apl_uvr": 0.1, "switch_cathar_speech": 1.5}
DISTANCE.update({"region_cathar": 3.0, "region_apl_v10_lite": 3.0})
SEEN = {}


def _scaled(source, out, scale):
    data, rate = sf.read(str(source))
    return _wav(out, data * scale, rate)


def _fake_render(source, folder, engine, strategy, duration=None):
    del strategy, duration
    Path(folder).mkdir(parents=True, exist_ok=True)
    return _scaled(source, Path(folder) / f"{engine}.wav", SCALE[engine])


def _fake_child(source, preset_dir, engine, strategy, overlay_path, stage_cache=None):
    del engine, strategy, stage_cache
    name = Path(preset_dir).name.removeprefix("preset_")
    SEEN.setdefault("overlays", {})[name] = yaml.safe_load(Path(overlay_path).read_text(encoding="utf-8"))
    return _scaled(source, Path(preset_dir) / f"{name}.wav", SCALE[name])


def _verdict(_source, render):
    value = DISTANCE[Path(render).stem]
    return judge.Verdict({"hiss_prog_excess_db.output.median": value}, [], value, 0.1)


@pytest.fixture(name="tape")
def _tape(tmp_path, monkeypatch):
    """A 30 s tape: one 20 s speech scene (cluster 0), then two 5 s scenes of cluster 1."""
    SEEN.clear()
    original = _wav(tmp_path / "o.wav", 0.1 * np.sin(np.arange(SECONDS * RATE) / 5.0) + 0.01)
    scenes = [_scene(0, 20 * RATE, 0), _scene(20 * RATE, 25 * RATE, 1), _scene(25 * RATE, SECONDS * RATE, 0)]
    monkeypatch.setattr(two_pass, "_segmentation", lambda *_a: Segmentation(RATE, scenes, []))
    monkeypatch.setattr(two_pass, "_scan", lambda _source, engine: {"mode": APL, "sync_method": "shift"})
    monkeypatch.setattr(two_pass, "render", _fake_render)
    monkeypatch.setattr(two_pass, "_engine_available", lambda engine: True)
    monkeypatch.setattr(presets, "run_child", _fake_child)
    monkeypatch.setattr(judge, "judge", _verdict)
    learned = _wav(tmp_path / "learned.wav", np.zeros(4))
    monkeypatch.setattr(cathar, "_learned_print", lambda *_a: learned)
    for name, value in {"TWO_PASS_CANDIDATES": [], "TWO_PASS_CONCURRENT_CATHAR": False, "TWO_PASS_ENGINE_EAR_PICK": False}.items():
        monkeypatch.setattr(two_pass.cfg, name, value)
    return original


def _run(tmp_path, monkeypatch, original, switches):
    for name, value in switches.items():
        monkeypatch.setattr(two_pass.cfg, name, value)
    restored = two_pass._restored
    monkeypatch.setattr(two_pass, "_restored", lambda groups, *a: SEEN.update(groups=groups) or restored(groups, *a))
    monkeypatch.setattr(
        processing, "_align_stems", lambda ref, src, dst, **kw: SEEN.update(output=Path(src)) or Path(dst).write_bytes(b"x")
    )
    monkeypatch.setattr(processing, "_final_mux_single_audio_step", lambda *a, **kw: None)
    assert two_pass.run("auto", tmp_path, original, tmp_path / "v.mkv", tmp_path / "out.mkv", float(SECONDS)) is True
    return SEEN["groups"], SEEN["output"]


def test_a_switched_model_wins_and_is_blended_in_the_gain_domain(tmp_path, monkeypatch, tape):
    groups, output = _run(tmp_path, monkeypatch, tape, {"TWO_PASS_MODEL_SWITCH": True})
    assert [group.engine for group in groups] == ["switch_apl_uvr"] * 2
    assert output.name == "blended.wav" and sf.info(str(output)).frames == SECONDS * RATE
    incumbent = sf.read(str(tmp_path / "two_pass" / "incumbent" / f"{APL}.wav"))[0]
    assert np.allclose(sf.read(str(output))[0], incumbent, atol=1e-4)


def test_only_choices_other_than_the_incumbents_are_rendered_with_the_tapes_prints(tmp_path, monkeypatch, tape):
    _run(tmp_path, monkeypatch, tape, {"TWO_PASS_MODEL_SWITCH": True})
    overlays = SEEN["overlays"]
    assert set(overlays) == {"switch_apl_music", "switch_apl_uvr", "switch_cathar_speech"}
    contexts = [Path(overlay[switch.CONTEXT_KEY], "input_gain.json") for overlay in overlays.values()]
    assert list(filter(Path.is_file, contexts)) == contexts


def test_the_switched_children_carry_the_whole_tapes_cathar_print_and_their_model(tmp_path, monkeypatch, tape):
    _run(tmp_path, monkeypatch, tape, {"TWO_PASS_MODEL_SWITCH": True})
    overlays = SEEN["overlays"]
    assert Path(overlays["switch_cathar_speech"][switch.CONTEXT_KEY], "cathar_print.np.json").is_file()
    assert overlays["switch_apl_uvr"]["apl_neural_model"] == "UVR-DeNoise-Lite.pth"


def test_the_switch_widens_the_padding_to_eight_seconds(monkeypatch):
    monkeypatch.setattr(switch.cfg, "TWO_PASS_PAD_S", 2.0)
    monkeypatch.setattr(switch.cfg, "TWO_PASS_MODEL_SWITCH", False)
    assert switch.pad_samples(100) == 200
    monkeypatch.setattr(switch.cfg, "TWO_PASS_MODEL_SWITCH", True)
    assert switch.pad_samples(100) == 800
    monkeypatch.setattr(switch.cfg, "TWO_PASS_PAD_S", 10.0)
    assert switch.pad_samples(100) == 1000


def test_region_select_cuts_whole_tape_renders_for_the_gate(tmp_path, monkeypatch, tape):
    DISTANCE["region_cathar"] = 0.05
    try:
        switches = {"TWO_PASS_REGION_SELECT": True, "TWO_PASS_REGION_CANDIDATES": [APL, CATHAR, "apl_v10_lite", "nope"]}
        groups, output = _run(tmp_path, monkeypatch, tape, switches)
    finally:
        DISTANCE["region_cathar"] = 3.0
    assert [group.engine for group in groups] == ["region_cathar"] * 2
    assert set(groups[0].renders) >= {"region_cathar", "region_apl_v10_lite"}
    assert output.name == "blended.wav"
    assert (tmp_path / "two_pass" / "region_cathar" / f"{CATHAR}.wav").is_file()


def test_a_failed_region_candidate_is_left_out(tmp_path, monkeypatch, tape):
    def broken(*_args, **_kwargs):
        raise RuntimeError("no child")

    monkeypatch.setattr(presets, "run_child", broken)
    switches = {"TWO_PASS_REGION_SELECT": True, "TWO_PASS_REGION_CANDIDATES": ["apl_v10_lite"]}
    groups, output = _run(tmp_path, monkeypatch, tape, switches)
    assert all(not any(name.startswith("region_") for name in group.renders) for group in groups)
    assert output.name != "blended.wav"


def test_with_the_keys_off_nothing_is_added(tmp_path, monkeypatch, tape):
    monkeypatch.setattr(region_blend, "blend", lambda *a, **k: pytest.fail("blended"))
    groups, output = _run(tmp_path, monkeypatch, tape, {"TWO_PASS_MODEL_SWITCH": False, "TWO_PASS_REGION_SELECT": False})
    assert not SEEN.get("overlays")
    assert not any(switch.is_blended(name) for group in groups for name in group.renders)
    assert output.name in ("stitched.wav", f"{APL}.wav")


def test_signatures_read_the_model_and_the_profile(monkeypatch):
    music = {"profile": {"tonal_persistence": 0.2}}
    monkeypatch.setitem(switch.cfg.CONFIG, "apl_music_neural_model", "")
    assert switch.signature(APL, {}, music) == (APL, "chain")
    assert switch.signature(APL, {"apl_music_neural_model": "dir/m.ckpt"}, music) == (APL, "m.ckpt")


def test_signatures_read_cathars_profile():
    music = {"profile": {"tonal_persistence": 0.2}}
    assert switch.signature(CATHAR, {}, music)[1] == "music"
    assert switch.signature(CATHAR, {"cathar_music_profile": False}, music) == (CATHAR, "speech")
    assert switch.signature(CATHAR, {}, {}) == (CATHAR, "speech")


def test_only_switch_and_region_names_are_blended():
    assert [switch.is_blended(name) for name in ("switch_x", "region_y", "incumbent", None)] == [True, True, False, False]


def test_the_incumbents_own_cathar_print_is_reused(tmp_path):
    own = tmp_path / "incumbent" / "cathar" / "noise_x_single_4s.np.json"
    own.parent.mkdir(parents=True)
    own.write_text("{}", encoding="utf-8")
    incumbent = two_pass.Incumbent(tmp_path / "r.wav", {}, CATHAR, tmp_path / "o.wav", tmp_path / "incumbent")
    assert switch._cathar_print(incumbent, tmp_path / "o.wav", tmp_path) == own


def test_a_cathar_print_that_cannot_be_learned_is_none(tmp_path, monkeypatch):
    original = _wav(tmp_path / "o.wav", np.zeros(RATE))

    def broken(*_args):
        raise RuntimeError("no cathar")

    monkeypatch.setattr(cathar, "_learned_print", broken)
    incumbent = two_pass.Incumbent(tmp_path / "r.wav", {}, APL, original, tmp_path / "incumbent")
    assert switch._cathar_print(incumbent, original, tmp_path) is None


def test_unknown_or_unavailable_region_candidates_are_skipped(monkeypatch):
    incumbent = two_pass.Incumbent(Path("r.wav"), {}, APL)
    assert switch._alternate_spec("nope") == (None, None)
    assert not switch._runnable(None, None, incumbent) and not switch._runnable(APL, {}, incumbent)
    monkeypatch.setattr(two_pass, "_engine_available", lambda engine: False)
    assert not switch._runnable(CATHAR, {}, incumbent)
    monkeypatch.setattr(switch.cfg, "TWO_PASS_REGION_SELECT", False)
    assert not switch.render_alternates(Path("o.wav"), Path("f"), incumbent, 1.0)
    switch.add_regions(None, Path("f"), RATE, None)


def test_region_candidates_normalise_to_engines_and_presets():
    table = {"apl_v10": {}}
    assert presets.normalize_region_candidates(None, table) == [APL, CATHAR]
    assert presets.normalize_region_candidates("cathar", table) == [APL, CATHAR]
    assert presets.normalize_region_candidates([CATHAR, "apl_v10", "nope", CATHAR], table) == [CATHAR, "apl_v10"]


def test_the_model_candidates_join_the_switch_choices(monkeypatch):
    monkeypatch.setattr(switch.cfg, "TWO_PASS_MODEL_CANDIDATES", ["deepfilternet3"])
    chosen = switch.choices()["switch_apl_deepfilternet3"]
    assert chosen == (APL, {"neural_model_switch": "deepfilternet3"})
    assert switch.signature(*chosen, {}) == (APL, "deepfilternet3")


def test_with_no_model_candidates_the_choices_are_the_shipped_five(monkeypatch):
    monkeypatch.setattr(switch.cfg, "TWO_PASS_MODEL_CANDIDATES", [])
    monkeypatch.setitem(switch.cfg.CONFIG, "neural_model_switch", "")
    assert len(switch.choices()) == 5
    assert switch.signature(APL, {}, {})[1] != ""


def test_a_later_pieces_padding_never_overwrites_an_earlier_scene(tmp_path):
    render = _wav(tmp_path / "r.wav", np.concatenate([np.full(150, 1.0), np.full(150, 2.0)]))
    group = two_pass.Group(("k",), [_scene(0, 100), _scene(100, 200)], pieces=[(0, 150, 0), (50, 200, 150)])
    group.renders, group.engine = {APL: render}, APL
    out = switch.GroupSource(group, (RATE, RATE)).read(0, 200)[:, 0]
    assert np.all(out[:100] == 1.0) and np.all(out[100:] == 2.0)


def test_the_groups_choices_come_back_when_the_base_fails(tmp_path, monkeypatch):
    span = _wav(tmp_path / "incumbent.wav", np.zeros(10))
    group = two_pass.Group(("k",), [_scene(0, 10)], pieces=[(0, 10, 0)], engine="switch_apl_uvr", gain=0.5, source=tmp_path / "g.wav")
    group.renders = {two_pass.INCUMBENT: span}

    def failing(*_a):
        assert group.engine == two_pass.INCUMBENT and group.gain == 1.0
        raise RuntimeError("stitch")

    monkeypatch.setattr(switch, "_base", failing)
    monkeypatch.setattr(two_pass, "cut_incumbent", lambda *_a: pytest.fail("the gate's span is reused"))
    with pytest.raises(RuntimeError):
        switch._base_without([group], [group], None, (tmp_path, RATE, 10))
    assert (group.engine, group.gain, group.renders[two_pass.INCUMBENT]) == ("switch_apl_uvr", 0.5, span)


def test_a_group_the_gate_left_no_span_is_cut(tmp_path, monkeypatch):
    group = two_pass.Group(("k",), [_scene(0, 10)], pieces=[(0, 10, 0)], source=tmp_path / "g.wav")
    incumbent = type("Incumbent", (), {"path": tmp_path / "whole.wav"})()
    monkeypatch.setattr(two_pass, "cut_incumbent", lambda wav, grp, path, rate: Path(path))
    switch._as_incumbent(group, incumbent, RATE)
    assert group.renders[two_pass.INCUMBENT] == tmp_path / "incumbent.wav"
