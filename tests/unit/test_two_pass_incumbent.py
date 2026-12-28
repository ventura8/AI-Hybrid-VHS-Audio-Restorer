"""The two-pass incumbent gate: the single pass is kept unless a group render beats it on the ear (`two_pass.gate`)."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from modules import processing, two_pass, two_pass_parallel
from modules.vhs_segments import Segmentation
from tests.unit.test_two_pass import RATE, _fake_render, _scene, _wav

pytestmark = [pytest.mark.usefixtures("group_engines"), pytest.mark.usefixtures("renders_by_name")]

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
    monkeypatch.setattr(two_pass_parallel, "_render_key", str)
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
    assert len(lines) == 1
    assert "Incumbent gate:" in lines[0]


def _install_own_refusal(monkeypatch, lines):
    from modules import two_pass_gate_context, two_pass_incumbent
    from modules.ear import judge

    pump = "hiss_pump_db.output.median"
    tape_verdicts = {"incumbent": judge.Verdict({HISS: 2.0}, [], 6.0, 1.2), "cathar": judge.Verdict({HISS: 0.2}, [], 0.6, 1.2)}
    own_verdicts = {
        "incumbent": judge.Verdict({HISS: 2.0, pump: 1.0}, [], 6.0, 1.2),
        "cathar": judge.Verdict({HISS: 0.2, pump: 9.0}, [], 0.6, 1.2),
    }

    def fake(_source, render, tape=None):
        return (own_verdicts if tape is None else tape_verdicts)[Path(render).stem]

    monkeypatch.setattr(two_pass_gate_context, "tapes", lambda *_a: dict.fromkeys(("incumbent", "cathar"), SimpleNamespace(key="t")))
    monkeypatch.setattr(judge, "judge", fake)
    monkeypatch.setattr(two_pass_incumbent, "log_msg", lines.append)
    monkeypatch.setattr(two_pass_gate_context, "log_msg", lines.append)


def _find_line(lines, marker):
    return next(line for line in lines if marker in line)


def test_gate_logs_own_context_refusal_instead_of_tie(tmp_path, monkeypatch):
    """A candidate refused by `Own-context check` logs its refusing guards rather than `tie`, keeping the same pick."""
    from modules import gate_text

    lines = []
    _install_own_refusal(monkeypatch, lines)
    original = _wav(tmp_path / "o.wav", np.arange(400) / 400.0)
    group = two_pass.Group((0,), [_scene(100, 200)], pieces=[(50, 250, 0)], engine="cathar", gain=0.5)
    group.renders["cathar"] = _wav(tmp_path / "cathar.wav", np.zeros(200))
    choice = two_pass.gate(group, tmp_path / "s.wav", tmp_path, two_pass.Incumbent(original, {}), RATE)
    gate_line = _find_line(lines, "Incumbent gate:")
    assert choice == "incumbent"
    assert f"cathar 0.60 {gate_text.OWN_CONTEXT_REFUSED} hiss_pump_db" in gate_line
    assert " tie" not in gate_line
