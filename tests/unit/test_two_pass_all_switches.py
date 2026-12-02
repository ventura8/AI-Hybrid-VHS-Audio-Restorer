"""Every two-pass switch at once on a synthetic 3-scene tape: presets, the cluster gate, own-span judging, the tape's
engine left out as a candidate and the adaptive seam fade compose; the defaults keep v1.5.0's path."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from modules import processing, two_pass
from modules import two_pass_cluster as tpc
from modules import two_pass_presets as presets
from modules.ear import judge
from modules.vhs_segments import Segmentation
from tests.unit.test_two_pass import RATE, _scene, _wav

SECONDS = 30
# Each candidate's render is the group source scaled by its own factor, so every level gain is known.
SCALE = {"auto_pure_linear": 0.9, "cathar": 0.5, "apl_v10_lite": 0.7, "cathar_bias25": 0.6}
# The ear's distance per candidate (by file stem): the lite preset wins wherever it is read.
DISTANCE = {"incumbent": 2.0, "auto_pure_linear": 1.0, "cathar": 1.9, "apl_v10_lite": 0.2, "cathar_bias25": 1.5}
SWITCHES = {
    "TWO_PASS_CANDIDATES": ["apl_v10_lite", "cathar_bias25"],
    "TWO_PASS_CLUSTER_GATE": True,
    "TWO_PASS_JUDGE_OWN_SPAN": True,
    "TWO_PASS_ENGINE_CANDIDATE": False,
    "TWO_PASS_SEAM_FADE": "adaptive",
}


def _scaled(source, out, scale):
    data, rate = sf.read(str(source))
    return _wav(out, data * scale, rate)


def _fake_render(source, folder, engine, strategy, duration=None):
    del strategy, duration
    Path(folder).mkdir(parents=True, exist_ok=True)
    return _scaled(source, Path(folder) / f"{engine}.wav", SCALE[engine])


def _fake_child(source, preset_dir, engine, strategy, overlay_path, stage_cache=None):
    del engine, strategy, overlay_path, stage_cache
    name = Path(preset_dir).name.removeprefix("preset_")
    return _scaled(source, Path(preset_dir) / f"{name}.wav", SCALE[name])


def _verdict(_source, render):
    value = DISTANCE[Path(render).stem]
    return judge.Verdict({"hiss_prog_excess_db.output.median": value}, [], value, 0.1)


@pytest.fixture(name="tape")
def _tape(tmp_path, monkeypatch):
    """A 30 s tape: one 20 s speech scene (cluster 0) and two 5 s scenes of cluster 1 (speech, then music)."""
    original = _wav(tmp_path / "o.wav", 0.1 * np.sin(np.arange(SECONDS * RATE) / 5.0) + 0.01)
    scenes = [_scene(0, 20 * RATE, 0), _scene(20 * RATE, 25 * RATE, 1), _scene(25 * RATE, SECONDS * RATE, 1, "music")]
    monkeypatch.setattr(two_pass, "_segmentation", lambda *_a: Segmentation(RATE, scenes, []))
    monkeypatch.setattr(two_pass, "_scan", lambda _source, engine: {"mode": "auto_pure_linear", "sync_method": "shift"})
    monkeypatch.setattr(two_pass, "render", _fake_render)
    monkeypatch.setattr(two_pass, "_engine_available", lambda engine: True)
    monkeypatch.setattr(presets, "run_child", _fake_child)
    monkeypatch.setattr(judge, "judge", _verdict)
    return original


def _run(tmp_path, monkeypatch, original, switches):
    """two_pass.run with `switches`; returns (groups, the stitched or muxed file, the cluster gate's member lists)."""
    for name, value in switches.items():
        monkeypatch.setattr(two_pass.cfg, name, value)
    seen = _spy(monkeypatch)
    assert two_pass.run("auto", tmp_path, original, tmp_path / "v.mkv", tmp_path / "out.mkv", float(SECONDS)) is True
    return seen["groups"], seen["output"], seen["clusters"]


def _spy(monkeypatch):
    """Records the groups `_restored` stitches, the cluster gate's members and the file the sync reads; no mux."""
    seen = {"clusters": []}
    restored, judge_cluster = two_pass._restored, tpc.judge_cluster
    monkeypatch.setattr(two_pass, "_restored", lambda groups, *a: seen.update(groups=groups) or restored(groups, *a))
    monkeypatch.setattr(tpc, "judge_cluster", lambda members, *a: seen["clusters"].append(members) or judge_cluster(members, *a))
    monkeypatch.setattr(
        processing, "_align_stems", lambda ref, src, dst, **kw: seen.update(output=Path(src)) or Path(dst).write_bytes(b"x")
    )
    monkeypatch.setattr(processing, "_final_mux_single_audio_step", lambda *a, **kw: None)
    return seen


def test_every_switch_stitches_the_whole_tape(tmp_path, monkeypatch, tape):
    _groups, output, _clusters = _run(tmp_path, monkeypatch, tape, SWITCHES)
    assert output.name == "stitched.wav"
    assert sf.info(str(output)).frames == SECONDS * RATE


def test_every_choice_is_a_rendered_candidate(tmp_path, monkeypatch, tape):
    groups, _output, _clusters = _run(tmp_path, monkeypatch, tape, SWITCHES)
    assert [group.engine for group in groups] == ["apl_v10_lite"] * 3
    assert all(Path(group.renders[group.engine]).is_file() for group in groups)
    assert all("auto_pure_linear" not in group.renders for group in groups)


def test_the_short_groups_are_chosen_by_their_cluster(tmp_path, monkeypatch, tape):
    groups, _output, clusters = _run(tmp_path, monkeypatch, tape, SWITCHES)
    assert clusters == [groups[1:]]
    assert (tmp_path / "two_pass" / "group_00" / "own").is_dir()
    assert not (tmp_path / "two_pass" / "group_01" / "own").exists()


def test_each_winner_is_matched_to_its_incumbent_span(tmp_path, monkeypatch, tape):
    groups, _output, _clusters = _run(tmp_path, monkeypatch, tape, SWITCHES)
    # The incumbent is the tape's engine (0.9 of the source); the lite preset renders 0.7 of it.
    assert [round(group.gain, 3) for group in groups] == [round(0.9 / 0.7, 3)] * 3


def test_the_defaults_take_v150s_path(tmp_path, monkeypatch, tape):
    defaults = {"TWO_PASS_CANDIDATES": [], "TWO_PASS_CLUSTER_GATE": False, "TWO_PASS_JUDGE_OWN_SPAN": False}
    defaults.update({"TWO_PASS_ENGINE_CANDIDATE": True, "TWO_PASS_SEAM_FADE": "linear"})
    monkeypatch.setattr(presets, "run_child", lambda *a, **k: pytest.fail("a preset rendered"))
    groups, output, clusters = _run(tmp_path, monkeypatch, tape, defaults)
    assert clusters == [] and not list((tmp_path / "two_pass").glob("group_*/own"))
    assert [group.engine for group in groups] == ["auto_pure_linear"] * 3
    stitched = sf.read(str(output))[0]
    monkeypatch.setattr(two_pass, "_blend", lambda out_part, in_part: _v150_blend(out_part, in_part))
    assert np.array_equal(sf.read(str(two_pass._restored(groups, None, tape, tmp_path, RATE)))[0], stitched)


def _v150_blend(out_part, in_part):
    """v1.5.0's crossfade, before `two_pass_seam_fade`: the raised-cosine amplitude weights."""
    fade_out, fade_in = two_pass._fade(len(out_part))
    return out_part * fade_out + in_part * fade_in
