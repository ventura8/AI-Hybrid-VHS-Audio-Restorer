"""Two-pass restoration (`modules/two_pass.py`): grouping, engine rules, stitching and the processing hook."""

from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import soundfile as sf

from modules import processing, two_pass
from modules.vhs_segments import Scene, Segmentation

RATE = 8000


def _scene(start, stop, cluster=0, route="speech", crackle=False):
    return Scene(start, stop, "recording", cluster, route, {}, {"crackle": crackle, "clipped": False, "dropouts": 0})


def _wav(path, data, rate=RATE):
    sf.write(str(path), np.asarray(data, dtype=np.float32), rate, subtype="FLOAT")
    return path


def test_wanted_follows_the_switch_and_the_mode(monkeypatch):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_ENABLE", True)
    assert two_pass.wanted("auto") and two_pass.wanted("cathar") and not two_pass.wanted("hybrid")
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_ENABLE", False)
    assert not two_pass.wanted("auto")


def test_scenes_group_by_cluster_route_and_damage():
    scenes = [_scene(0, 10), _scene(10, 20, 1), _scene(20, 30), _scene(30, 40, 0, "music"), _scene(40, 50, 0, "speech", True)]
    groups = two_pass.group_scenes(scenes)
    assert [len(g.scenes) for g in groups] == [2, 1, 1, 1]
    assert groups[0].scenes == [scenes[0], scenes[2]]
    assert groups[0].seconds(10) == 2.0


def test_rule_engine(monkeypatch):
    group = two_pass.Group((0, "speech", False, False), [])
    damaged = two_pass.Group((0, "speech", True, False), [])
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_ENGINE_PER_SCENE", True)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_RULE_DAMAGE_CATHAR", False)
    assert two_pass.rule_engine("cathar", group, "auto_pure_linear") == "cathar"
    assert two_pass.rule_engine("auto", group, "cathar") == "cathar"
    assert two_pass.rule_engine("auto", group, "auto_ffmpeg_native") is None
    assert two_pass.rule_engine("auto", damaged, "auto_pure_linear") == "auto_pure_linear"


def test_rule_engine_damage_rule_and_per_scene_switch(monkeypatch):
    group = two_pass.Group((0, "speech", False, False), [])
    damaged = two_pass.Group((0, "speech", True, False), [])
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_ENGINE_PER_SCENE", True)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_RULE_DAMAGE_CATHAR", True)
    assert two_pass.rule_engine("auto", damaged, "auto_pure_linear") == "cathar"
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_ENGINE_PER_SCENE", False)
    assert two_pass.rule_engine("auto", group, "cathar") is None


def test_group_source_joins_the_padded_scenes(tmp_path):
    original = _wav(tmp_path / "o.wav", np.stack([np.arange(100.0), -np.arange(100.0)], axis=1) / 100)
    group = two_pass.Group((0,), [_scene(10, 20), _scene(60, 100)])
    source = two_pass.write_group_source(original, group, tmp_path, 5)
    data, _rate = sf.read(str(source))
    assert group.pieces == [(5, 25, 0), (55, 100, 20)]
    np.testing.assert_allclose(data[:20, 0] * 100, np.arange(5, 25), atol=1e-4)
    np.testing.assert_allclose(data[20:, 0] * 100, np.arange(55, 100), atol=1e-4)


def test_sync_method_prefers_dtw():
    groups = [two_pass.Group((0,), [], engine="cathar", strategies={"cathar": {"sync_method": "shift"}})]
    assert two_pass._sync_method(groups) == "shift"
    groups.append(two_pass.Group((1,), [], engine="cathar", strategies={"cathar": {"sync_method": "dtw"}}))
    assert two_pass._sync_method(groups) == "dtw"
    assert two_pass._sync_method([two_pass.Group((0,), [], engine="cathar")]) is None


def test_a_one_scene_tape_runs_the_single_pass(tmp_path):
    single = Segmentation(RATE, [_scene(0, 100)], [])
    with mock.patch.object(two_pass, "_segmentation", return_value=single):
        with mock.patch.object(two_pass, "log_msg") as logged:
            assert two_pass.run("auto", tmp_path, tmp_path / "o.wav", tmp_path / "v.mkv", tmp_path / "out.mkv", 1.0) is False
    assert "one scene" in logged.call_args.args[0]


def _fake_render(source, folder, engine, strategy, duration=None):
    del strategy, duration
    Path(folder).mkdir(parents=True, exist_ok=True)
    out = Path(folder) / f"{engine}.wav"
    data, rate = sf.read(str(source))
    sf.write(str(out), data * (0.5 if engine == "cathar" else 1.0), rate, subtype="FLOAT")
    return out


def test_run_falls_back_when_no_engine_applies(tmp_path, monkeypatch):
    original = _wav(tmp_path / "o.wav", np.zeros(2 * RATE))
    monkeypatch.setattr(two_pass, "_segmentation", lambda *_a: Segmentation(RATE, [_scene(0, RATE), _scene(RATE, 2 * RATE, 1)], []))
    monkeypatch.setattr(two_pass, "_scan", lambda *_a: {"mode": "auto_ffmpeg_native"})
    assert two_pass.run("auto", tmp_path, original, tmp_path / "v.mkv", tmp_path / "o.mkv", 2.0) is False


def test_ear_pick_renders_both_engines_and_asks_the_judge(tmp_path, monkeypatch):
    from modules.ear import judge

    group = two_pass.Group((0,), [_scene(0, 100)])
    monkeypatch.setattr(two_pass, "_scan", lambda _s, engine: {"mode": engine})
    monkeypatch.setattr(two_pass, "render", lambda _s, _f, engine, _st, *_a: Path(f"{engine}.wav"))
    key = "hiss_prog_excess_db.output.median"
    good, bad = judge.Verdict({key: 0.3}, [], 0.9, 1.2), judge.Verdict({key: 1.7}, [], 5.1, 1.2)
    monkeypatch.setattr(judge, "judge", lambda _s, render: good if "cathar" in str(render) else bad)
    assert two_pass._ear_pick(group, tmp_path / "s.wav", tmp_path, "auto_pure_linear") == "cathar"
    assert set(group.renders) == {"auto_pure_linear", "cathar"}


def test_verdict_text_names_an_unread_verdict_and_its_trips():
    from modules.ear import judge

    assert "unread" in two_pass._verdict_text("x", judge.Verdict())
    assert "trips 1" in two_pass._verdict_text("x", judge.Verdict({}, ["g"], 1.0))


_PUMP, _SOFT = "hiss_pump_db.output.median", "hiss_prog_kept_soft_db.output.median"


@pytest.mark.parametrize(
    ("readings", "trips", "distance", "choice", "expected"),
    [
        ({}, [_PUMP, "g.output.tail"], 1.0, "incumbent", "c 1.00 trips hiss_pump_db,g"),
        ({_PUMP: 9.0, _SOFT: -20.0}, [], 2.0, "incumbent", "c 2.00 moved hiss_pump_db,hiss_prog_kept_soft_db"),
        ({_PUMP: 1.0, _SOFT: -10.0}, [], 4.5, "incumbent", "c 4.50 tie"),
        ({_PUMP: 1.0, _SOFT: -10.0}, [], 6.0, "incumbent", "c 6.00"),
        ({_PUMP: 1.0, _SOFT: -10.0}, [], 4.5, "c", "c 4.50"),
        ({}, [], None, "incumbent", "c unread"),
    ],
)
def test_gate_text_names_why_a_candidate_lost(readings, trips, distance, choice, expected):
    from modules.ear import judge

    held = judge.Verdict({_PUMP: 1.0, _SOFT: -10.0}, [], 5.0, 1.0)
    assert two_pass._gate_text("c", judge.Verdict(readings, trips, distance, 1.0), held, choice) == expected


def test_decide_takes_the_ear_pick_on_a_long_enough_group(tmp_path, monkeypatch):
    group = two_pass.Group((0, "speech", False, False), [_scene(0, 60 * RATE)])
    monkeypatch.setattr(two_pass, "_scan", lambda _s, engine: {"mode": "auto_pure_linear" if engine == "auto" else engine})
    monkeypatch.setattr(two_pass, "_ear_pick", lambda g, *_a: g.renders.setdefault("cathar", Path("c.wav")) and "cathar")
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_ENGINE_EAR_PICK", True)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_ENGINE_PER_SCENE", True)
    monkeypatch.setattr(two_pass, "level_gain", lambda *_a: 0.5)
    assert two_pass._decide("auto", group, tmp_path / "s.wav", tmp_path, RATE, "auto_pure_linear")
    assert (group.engine, group.gain) == ("cathar", 0.5)


def test_level_gain_brings_the_render_to_its_source(tmp_path):
    loud = np.sin(np.arange(4 * RATE) / 3.0) * 0.5
    source, restored = _wav(tmp_path / "s.wav", loud), _wav(tmp_path / "r.wav", loud * 0.5)
    assert two_pass.level_gain(source, restored) == pytest.approx(2.0, rel=1e-3)
    assert two_pass.level_gain(source, _wav(tmp_path / "e.wav", np.zeros(10))) == 1.0


def test_processing_runs_two_pass_first(monkeypatch, tmp_path):
    monkeypatch.setattr(processing, "PROCESS_MODE", "cathar")
    monkeypatch.setattr(two_pass, "wanted", lambda _m: True)
    monkeypatch.setattr(two_pass, "run", lambda *_a: True)
    monkeypatch.setattr(processing, "_dispatch_mode_pipeline", lambda *_a, **_k: pytest.fail("the single pass ran"))
    processing._run_processing_mode(tmp_path, tmp_path / "o.wav", tmp_path / "v", tmp_path / "f", 1.0)
    monkeypatch.setattr(two_pass, "run", lambda *_a: False)
    ran = []
    monkeypatch.setattr(processing, "_dispatch_mode_pipeline", lambda *a, **_k: ran.append(a[0]))
    processing._run_processing_mode(tmp_path, tmp_path / "o.wav", tmp_path / "v", tmp_path / "f", 1.0)
    assert ran == ["cathar"]


def test_ear_pick_warns_when_neither_render_was_read(tmp_path, monkeypatch):
    from modules.ear import judge

    group = two_pass.Group((0,), [_scene(0, 100)])
    monkeypatch.setattr(two_pass, "_scan", lambda _s, engine: {"mode": engine})
    monkeypatch.setattr(two_pass, "render", lambda _s, _f, engine, _st, *_a: Path(f"{engine}.wav"))
    monkeypatch.setattr(judge, "judge", lambda *_a: judge.Verdict())
    logged = []
    monkeypatch.setattr(two_pass, "log_msg", lambda message, **kw: logged.append((message, kw.get("level"))))
    assert two_pass._ear_pick(group, tmp_path / "s.wav", tmp_path, "cathar") == "cathar"
    assert any(level == "WARNING" and "neither" in message for message, level in logged)


def test_level_gain_is_bounded_and_ignores_a_silent_render(tmp_path):
    loud = np.sin(np.arange(4 * RATE) / 3.0) * 0.5
    source = _wav(tmp_path / "s.wav", loud)
    assert two_pass.level_gain(source, _wav(tmp_path / "q.wav", loud * 1e-3)) == pytest.approx(10.0 ** (12.0 / 20.0))
    assert two_pass.level_gain(source, _wav(tmp_path / "z.wav", loud * 1e-6)) == 1.0
    assert two_pass.level_gain(_wav(tmp_path / "t.wav", loud * 1e-3), _wav(tmp_path / "l.wav", loud)) == pytest.approx(10.0 ** (-0.6))


def test_segmentation_passes_the_scene_minimum(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(two_pass.vhs_analysis, "analyse", lambda *_a: "analysis")
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_EVENT_MAX_S", 0.5)

    def fake_segment(analysis, min_scene_s, event_max_s):
        seen["args"] = (analysis, min_scene_s, event_max_s)
        return Segmentation(RATE, [], [])

    monkeypatch.setattr(two_pass.vhs_segments, "segment", fake_segment)
    two_pass._segmentation(tmp_path / "o.wav", tmp_path)
    assert seen["args"] == ("analysis", two_pass.vhs_segments.MIN_SCENE_S, 0.5)
