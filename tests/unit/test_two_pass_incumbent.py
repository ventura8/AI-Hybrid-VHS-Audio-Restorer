"""The two-pass incumbent gate: the single pass is kept unless a group render beats it on the ear (`two_pass.gate`)."""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from modules import processing, two_pass
from modules.vhs_segments import Segmentation
from tests.unit.test_two_pass import RATE, _fake_render, _scene, _wav

HISS = "hiss_prog_excess_db.output.median"


def test_run_renders_each_group_stitches_syncs_and_muxes(tmp_path, monkeypatch):
    original = _wav(tmp_path / "o.wav", np.sin(np.arange(4 * RATE) / 5.0))
    scenes = [_scene(0, RATE * 2, 0), _scene(RATE * 2, RATE * 4, 1, "music")]
    monkeypatch.setattr(two_pass, "_segmentation", lambda *_a: Segmentation(RATE, scenes, [{"kind": "clicks", "start": 5, "stop": 9}]))
    monkeypatch.setattr(
        two_pass, "_scan", lambda _source, engine: {"mode": "cathar" if engine == "auto" else engine, "sync_method": "shift"}
    )
    monkeypatch.setattr(two_pass, "render", _fake_render)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_ENGINE_EAR_PICK", False)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_ENGINE_PER_SCENE", True)
    calls = {}
    monkeypatch.setattr(
        processing, "_align_stems", lambda ref, src, dst, **kw: calls.update(align=(ref, src, kw)) or Path(dst).write_bytes(b"x")
    )
    monkeypatch.setattr(processing, "_final_mux_single_audio_step", lambda *a, **kw: calls.update(mux=a))
    _judge_by_name(monkeypatch, {"incumbent": 2.0, "cathar": 0.2})
    assert two_pass.run("auto", tmp_path, original, tmp_path / "v.mkv", tmp_path / "out.mkv", 4.0) is True
    _assert_synced_stitch_and_groups(tmp_path, calls)


def _judge_by_name(monkeypatch, values):
    """The judge reads the hiss under the programme by the render's file stem (`values`; others 5.0)."""
    from modules.ear import judge

    def fake(_source, render):
        value = values.get(Path(render).stem, 5.0)
        return judge.Verdict({"hiss_prog_excess_db.output.median": value}, [], 3.0 * value, 1.2)

    monkeypatch.setattr(judge, "judge", fake)


def _assert_synced_stitch_and_groups(tmp_path, calls):
    """The stitch was synced length-preserving, runs the whole tape, and the groups file names the engine."""
    assert calls["align"][2] == {"sync_method": "shift", "length_preserving": True}
    stitched, _rate = sf.read(str(calls["align"][1]))
    assert len(stitched) == 4 * RATE
    assert json.loads((tmp_path / "two_pass" / "groups.json").read_text(encoding="utf-8"))[0]["engine"] == "cathar"


def _incumbent_run(tmp_path, monkeypatch, values):
    original = _wav(tmp_path / "o.wav", np.sin(np.arange(4 * RATE) / 5.0))
    scenes = [_scene(0, RATE * 2, 0), _scene(RATE * 2, RATE * 4, 1, "music")]
    monkeypatch.setattr(two_pass, "_segmentation", lambda *_a: Segmentation(RATE, scenes, []))
    monkeypatch.setattr(two_pass, "_scan", lambda _source, engine: {"mode": "auto_pure_linear", "sync_method": "shift"})
    monkeypatch.setattr(two_pass, "render", _fake_render)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_ENGINE_EAR_PICK", False)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_ENGINE_PER_SCENE", True)
    _judge_by_name(monkeypatch, values)
    calls = {}
    monkeypatch.setattr(processing, "_align_stems", lambda ref, src, dst, **kw: calls.update(align=src) or Path(dst).write_bytes(b"x"))
    monkeypatch.setattr(processing, "_final_mux_single_audio_step", lambda *a, **kw: None)
    assert two_pass.run("auto", tmp_path, original, tmp_path / "v.mkv", tmp_path / "out.mkv", 4.0) is True
    return calls["align"], json.loads((tmp_path / "two_pass" / "groups.json").read_text(encoding="utf-8"))


def test_every_group_keeping_the_incumbent_muxes_the_single_pass(tmp_path, monkeypatch):
    restored, groups = _incumbent_run(tmp_path, monkeypatch, {"incumbent": 1.0, "auto_pure_linear": 0.9})
    assert Path(restored) == tmp_path / "two_pass" / "incumbent" / "auto_pure_linear.wav"
    assert [group["engine"] for group in groups] == ["incumbent", "incumbent"]
    assert not (tmp_path / "two_pass" / "stitched.wav").exists()


def test_a_group_render_better_outside_the_ties_replaces_the_incumbent(tmp_path, monkeypatch):
    restored, groups = _incumbent_run(tmp_path, monkeypatch, {"incumbent": 2.0, "auto_pure_linear": 0.2})
    assert Path(restored).name == "stitched.wav"
    assert [group["engine"] for group in groups] == ["auto_pure_linear", "auto_pure_linear"]


def test_gate_keeps_the_incumbent_when_the_render_moves_a_guard_past_max_move(tmp_path, monkeypatch):
    from modules.ear import judge

    pump = "hiss_pump_db.output.median"
    verdicts = {"incumbent": judge.Verdict({pump: 1.0}, [], 6.0, 1.2), "cathar": judge.Verdict({pump: 9.0}, [], 0.1, 1.2)}
    monkeypatch.setattr(judge, "judge", lambda _s, render: verdicts[Path(render).stem])
    original = _wav(tmp_path / "o.wav", np.arange(400) / 400.0)
    group = two_pass.Group((0,), [_scene(100, 200)], pieces=[(50, 250, 0)], engine="cathar", gain=0.5)
    group.renders["cathar"] = _wav(tmp_path / "cathar.wav", np.zeros(200))
    incumbent = two_pass.Incumbent(original, {"sync_method": "dtw"})
    assert two_pass.gate(group, tmp_path / "s.wav", tmp_path, incumbent, RATE) == "incumbent"
    assert (group.engine, group.gain, group.strategies["incumbent"]) == ("incumbent", 1.0, {"sync_method": "dtw"})


def test_gate_deltas_line_is_log_text_only(tmp_path, monkeypatch):
    """The `Gate deltas:` line follows the gate line and leaves the decision as `prefer_over` made it."""
    from modules import two_pass_incumbent
    from modules.ear import judge

    pump = "hiss_pump_db.output.median"
    verdicts = {"incumbent": judge.Verdict({pump: 1.0}, [], 6.0, 1.2), "cathar": judge.Verdict({pump: 9.0}, [], 0.1, 1.2)}
    monkeypatch.setattr(judge, "judge", lambda _s, render: verdicts[Path(render).stem])
    lines = []
    monkeypatch.setattr(two_pass_incumbent, "log_msg", lines.append)
    original = _wav(tmp_path / "o.wav", np.arange(400) / 400.0)
    group = two_pass.Group((0,), [_scene(100, 200)], pieces=[(50, 250, 0)], engine="cathar", gain=0.5)
    group.renders["cathar"] = _wav(tmp_path / "cathar.wav", np.zeros(200))
    expected = judge.prefer_over(verdicts["incumbent"], {"cathar": verdicts["cathar"]})
    choice = two_pass.gate(group, tmp_path / "s.wav", tmp_path, two_pass.Incumbent(original, {}), RATE)
    assert choice == expected == "incumbent"
    assert "Incumbent gate: incumbent" in lines[0]
    assert lines[1] == "    [Two-pass] Gate deltas: cathar=hiss_pump_db:1.00>9.00/3.00/12.00"


def test_gate_logs_no_deltas_line_when_nothing_moved(tmp_path, monkeypatch):
    from modules import two_pass_incumbent
    from modules.ear import judge

    verdicts = {"incumbent": judge.Verdict({HISS: 2.0}, [], 6.0, 1.2), "cathar": judge.Verdict({HISS: 0.2}, [], 0.6, 1.2)}
    monkeypatch.setattr(judge, "judge", lambda _s, render: verdicts[Path(render).stem])
    lines = []
    monkeypatch.setattr(two_pass_incumbent, "log_msg", lines.append)
    original = _wav(tmp_path / "o.wav", np.arange(400) / 400.0)
    group = two_pass.Group((0,), [_scene(100, 200)], pieces=[(50, 250, 0)], engine="cathar", gain=0.5)
    group.renders["cathar"] = _wav(tmp_path / "cathar.wav", np.zeros(200))
    two_pass.gate(group, tmp_path / "s.wav", tmp_path, two_pass.Incumbent(original, {}), RATE)
    assert len(lines) == 1 and "Incumbent gate:" in lines[0]


def test_cut_incumbent_maps_the_pieces_through_the_render_rate(tmp_path):
    render = _wav(tmp_path / "inc.wav", np.arange(2 * 4000) / 8000.0, rate=2 * RATE)
    group = two_pass.Group((0,), [], pieces=[(100, 300, 0), (3000, 3500, 200), (3900, 4100, 700)])
    cut, rate = sf.read(str(two_pass.cut_incumbent(render, group, tmp_path / "cut.wav", RATE)))
    assert rate == 2 * RATE and len(cut) == 2 * 900
    np.testing.assert_allclose(cut[:400] * 8000.0, np.arange(200, 600), atol=1e-3)
    np.testing.assert_allclose(cut[400:1400] * 8000.0, np.arange(6000, 7000), atol=1e-3)
    np.testing.assert_allclose(cut[1400:1600] * 8000.0, np.arange(7800, 8000), atol=1e-3)
    assert not cut[1600:].any()


def test_gate_matches_a_winning_render_to_the_incumbent_span_not_the_source(tmp_path, monkeypatch):
    from modules.ear import judge

    verdicts = {"incumbent": judge.Verdict({HISS: 2.0}, [], 6.0, 1.2), "cathar": judge.Verdict({HISS: 0.2}, [], 0.6, 1.2)}
    monkeypatch.setattr(judge, "judge", lambda _s, render: verdicts[Path(render).stem])
    tone = np.sin(np.arange(4 * RATE) / 5.0)
    incumbent = two_pass.Incumbent(_wav(tmp_path / "inc.wav", 0.4 * tone), {})
    source = _wav(tmp_path / "s.wav", 0.1 * tone[: 2 * RATE])
    group = two_pass.Group((0,), [_scene(0, 2 * RATE)], pieces=[(0, 2 * RATE, 0)], engine="cathar")
    group.renders["cathar"] = _wav(tmp_path / "cathar.wav", 0.2 * tone[: 2 * RATE])
    assert two_pass.gate(group, source, tmp_path, incumbent, RATE) == "cathar"
    assert group.gain == pytest.approx(2.0, rel=1e-3)


def test_the_auto_incumbent_runs_with_the_auto_scan_strategy(tmp_path, monkeypatch):
    scans, rendered = [], {}
    auto = {"mode": "cathar", "sync_method": "shift", "from": "auto"}

    def scan(_source, engine):
        scans.append(engine)
        return auto if engine == "auto" else {"from": engine}

    def fake_render(_source, folder, _engine, strategy, _duration=None):
        rendered[folder.name] = strategy
        return Path("x")

    monkeypatch.setattr(two_pass, "_scan", scan)
    monkeypatch.setattr(two_pass, "render", fake_render)
    original = _wav(tmp_path / "o.wav", np.zeros(RATE))
    engine, strategy = two_pass._tape_scan("auto", original)
    incumbent = two_pass.render_incumbent(original, tmp_path, engine, strategy)
    assert (engine, incumbent.strategy, rendered["incumbent"]["from"], scans) == ("cathar", auto, "auto", ["auto"])
    assert two_pass._tape_scan("cathar", tmp_path / "o.wav") == ("cathar", None)


def test_auto_without_per_scene_engines_renders_no_incumbent(tmp_path, monkeypatch):
    original = _wav(tmp_path / "o.wav", np.zeros(2 * RATE))
    monkeypatch.setattr(two_pass, "_segmentation", lambda *_a: Segmentation(RATE, [_scene(0, RATE), _scene(RATE, 2 * RATE, 1)], []))
    monkeypatch.setattr(two_pass, "_scan", lambda *_a: {"mode": "cathar"})
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_ENGINE_PER_SCENE", False)
    rendered = []
    monkeypatch.setattr(two_pass, "render", lambda *a: rendered.append(a))
    assert two_pass.run("auto", tmp_path, original, tmp_path / "v.mkv", tmp_path / "o.mkv", 2.0) is False
    assert rendered == []


def test_groups_that_cannot_render_mux_the_incumbent(tmp_path, monkeypatch):
    original = _wav(tmp_path / "o.wav", np.zeros(2 * RATE))
    monkeypatch.setattr(two_pass, "_segmentation", lambda *_a: Segmentation(RATE, [_scene(0, RATE), _scene(RATE, 2 * RATE, 1)], []))
    monkeypatch.setattr(two_pass, "_scan", lambda *_a: {"mode": "cathar", "sync_method": "dtw"})
    monkeypatch.setattr(two_pass, "render", _fake_render)
    monkeypatch.setattr(two_pass, "_render_groups", lambda *_a: False)
    calls = {}
    monkeypatch.setattr(
        processing, "_align_stems", lambda ref, src, dst, **kw: calls.update(align=(src, kw)) or Path(dst).write_bytes(b"x")
    )
    monkeypatch.setattr(processing, "_final_mux_single_audio_step", lambda *a, **kw: None)
    assert two_pass.run("cathar", tmp_path, original, tmp_path / "v.mkv", tmp_path / "o.mkv", 2.0) is True
    assert Path(calls["align"][0]) == tmp_path / "two_pass" / "incumbent" / "cathar.wav"
    assert calls["align"][1]["sync_method"] == "dtw"


def test_a_resume_after_a_segmentation_change_clears_the_group_and_incumbent_dirs(tmp_path, monkeypatch):
    original = _wav(tmp_path / "o.wav", np.sin(np.arange(4 * RATE) / 5.0))
    monkeypatch.setattr(two_pass, "_scan", lambda _source, engine: {"mode": "auto_pure_linear"})
    monkeypatch.setattr(two_pass, "_decide_and_gate", lambda *_a: True)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_CONCURRENT_CATHAR", False)
    folder = tmp_path / "two_pass"
    two_pass._render_groups("auto", [two_pass.Group((0,), [_scene(0, RATE)])], original, folder, RATE, (), "auto_pure_linear")
    stale = folder / "group_00" / "auto_pure_linear" / "stale.wav"
    stale.parent.mkdir()
    stale.write_bytes(b"x")
    two_pass._render_groups("auto", [two_pass.Group((0,), [_scene(0, RATE)])], original, folder, RATE, (), "auto_pure_linear")
    assert stale.exists()
    two_pass._render_groups("auto", [two_pass.Group((0,), [_scene(0, 2 * RATE)])], original, folder, RATE, (), "auto_pure_linear")
    assert not stale.exists() and (folder / "group_00" / "source.wav").exists()
    monkeypatch.setattr(two_pass, "render", lambda _s, f, engine, _st, *_a: Path(f) / engine)
    old = folder / "incumbent" / "old.wav"
    two_pass.render_incumbent(original, folder, "cathar", {"a": 1})
    old.write_bytes(b"x")
    two_pass.render_incumbent(original, folder, "cathar", {"a": 1})
    assert old.exists()
    two_pass.render_incumbent(original, folder, "cathar", {"a": 2})
    assert not old.exists()
