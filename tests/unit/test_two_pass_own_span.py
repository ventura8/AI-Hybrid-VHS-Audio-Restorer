"""`two_pass_judge_own_span`: the gate reads a group's own pieces, the padding trimmed; only the decision moves."""

import numpy as np
import soundfile as sf

from modules import config, two_pass
from modules import two_pass_cluster as tpc
from modules.ear import judge
from tests.unit.test_two_pass import RATE, _scene, _wav

HISS = "hiss_prog_excess_db.output.median"


def _error_judge(monkeypatch):
    """A judge whose hiss reading is 100 x the mean absolute difference between the render and its source."""

    def fake(source, render):
        src, _ = sf.read(str(source), always_2d=True)
        out, _ = sf.read(str(render), always_2d=True)
        count = min(len(src), len(out))
        value = 100.0 * float(np.mean(np.abs(out[:count].mean(axis=1) - src[:count].mean(axis=1))))
        return judge.Verdict({HISS: value}, [], 3.0 * value, 1.2)

    monkeypatch.setattr(judge, "judge", fake)


def _padding_hides_a_bad_render(tmp_path):
    """A 16 s scene padded 10 s a side; the incumbent is 0.1 off everywhere, the render exact in the padding and 0.2
    off on the scene's own 16 s (padded mean 0.089, own 0.2)."""
    clean = 0.3 * np.sin(np.arange(40 * RATE) / 7.0)
    original = _wav(tmp_path / "o.wav", clean)
    incumbent = two_pass.Incumbent(_wav(tmp_path / "inc.wav", clean + 0.1), {"mode": "x"})
    group = two_pass.Group((0, "speech", False, False), [_scene(12 * RATE, 28 * RATE)])
    folder = tmp_path / "g"
    folder.mkdir()
    source = two_pass.write_group_source(original, group, folder, 10 * RATE)
    data, _ = sf.read(str(source))
    own = slice(10 * RATE, 26 * RATE)
    data[own] += 0.2
    group.renders = {"bright": _wav(folder / "bright.wav", data)}
    group.strategies = {"bright": {}}
    return group, source, folder, incumbent


def test_on_by_default():
    assert config.TWO_PASS_JUDGE_OWN_SPAN is True


def test_the_padded_verdict_accepts_what_the_own_span_refuses(tmp_path, monkeypatch):
    _error_judge(monkeypatch)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_JUDGE_OWN_SPAN", False)
    group, source, folder, incumbent = _padding_hides_a_bad_render(tmp_path)
    assert two_pass.gate(group, source, folder, incumbent, RATE) == "bright"
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_JUDGE_OWN_SPAN", True)
    (tmp_path / "own").mkdir()
    group, source, folder, incumbent = _padding_hides_a_bad_render(tmp_path / "own")
    assert two_pass.gate(group, source, folder, incumbent, RATE) == "incumbent"
    assert sf.info(str(folder / "own" / "source.wav")).frames == 16 * RATE


def test_the_gain_and_the_render_stay_untrimmed(tmp_path, monkeypatch):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_JUDGE_OWN_SPAN", True)
    monkeypatch.setattr(judge, "judge", lambda _s, r: judge.Verdict({HISS: 0.2 if "bright" in str(r) else 2.0}, [], 1.0, 1.2))
    group, source, folder, incumbent = _padding_hides_a_bad_render(tmp_path)
    assert two_pass.gate(group, source, folder, incumbent, RATE) == "bright"
    assert group.renders["bright"] == folder / "bright.wav"
    assert group.gain == two_pass.level_gain(folder / "incumbent.wav", folder / "bright.wav")


def test_a_short_group_falls_back_to_its_cluster_with_context_around_its_own_scene(tmp_path, monkeypatch):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_JUDGE_OWN_SPAN", True)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_REGION_SELECT", False)
    clean = 0.3 * np.sin(np.arange(40 * RATE) / 7.0)
    original = _wav(tmp_path / "o.wav", clean)
    incumbent = two_pass.Incumbent(_wav(tmp_path / "inc.wav", clean), {"mode": "x"})
    group = two_pass.Group((0, "speech", False, False), [_scene(5 * RATE, 9 * RATE)])
    assert two_pass.judged_with_cluster(group, RATE)
    folder = tmp_path / "g"
    folder.mkdir()
    group.source = two_pass.write_group_source(original, group, folder, RATE)
    span = two_pass.cut_incumbent(incumbent.path, group, folder / "incumbent.wav", RATE)
    monkeypatch.setattr(judge, "judge", lambda *_a: judge.Verdict({HISS: 1.0}, [], 1.0, 1.2))
    assert tpc.judge_cluster([group], [span], original, incumbent.path, RATE) == "incumbent"
    joined, _ = sf.read(str(next(folder.glob("cluster_*")) / "source.wav"))
    np.testing.assert_allclose(joined, clean[: 15 * RATE], atol=1e-6)


def test_own_ranges_drop_the_padding():
    group = two_pass.Group((0,), [_scene(10, 20), _scene(60, 100)], pieces=[(5, 25, 0), (55, 100, 20)])
    assert tpc.own_ranges(group) == [(5, 15), (25, 65)]
    assert tpc.file_frames(group) == 65
