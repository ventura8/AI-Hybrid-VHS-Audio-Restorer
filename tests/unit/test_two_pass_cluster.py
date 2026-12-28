"""Short groups judged with their cluster-mates and padded with incumbent context (`modules/two_pass_cluster.py`)."""

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import soundfile as sf

from modules import two_pass
from modules import two_pass_cluster as tpc
from modules.ear import judge
from modules.vhs_segments import Segmentation
from tests.unit.test_two_pass import RATE, _scene, _wav
from tests.unit.test_two_pass_incumbent import _incumbent_run

pytestmark = [pytest.mark.usefixtures("group_engines"), pytest.mark.usefixtures("renders_by_name")]

HISS = "hiss_prog_excess_db.output.median"


def _verdict(value):
    return judge.Verdict({HISS: value}, [], 3.0 * value, 1.2)


def _member(tmp_path, name, scene, renders, pad=RATE):
    """A pending short group with its padded source written from `tmp_path/o.wav` and `renders` (name -> scale)."""
    folder = tmp_path / name
    folder.mkdir()
    group = two_pass.Group((0, "speech", False, False), [scene])
    group.source = two_pass.write_group_source(tmp_path / "o.wav", group, folder, pad)
    data, rate = sf.read(str(group.source))
    group.renders = {engine: _wav(folder / f"{engine}.wav", data * scale, rate) for engine, scale in renders.items()}
    group.pending = True
    return group


def _tape(tmp_path, seconds=40):
    original = _wav(tmp_path / "o.wav", 0.1 * np.sin(np.arange(seconds * RATE) / 5.0))
    return original, two_pass.Incumbent(_wav(tmp_path / "inc.wav", 0.05 * np.sin(np.arange(seconds * RATE) / 5.0)), {"mode": "x"})


def test_is_short_and_the_window_match_the_ear():
    assert tpc.MIN_JUDGED_S == judge.WINDOW_S
    assert tpc.is_short(two_pass.Group((0,), [_scene(0, 14 * RATE)]), RATE)
    assert not tpc.is_short(two_pass.Group((0,), [_scene(0, 15 * RATE)]), RATE)


def test_source_preset_keeps_the_own_span_reference(tmp_path):
    _tape(tmp_path)
    group = _member(tmp_path, "g", _scene(RATE, 3 * RATE), {"quiet": 0.5})
    files = {"source": group.renders["quiet"]}
    source, judged = tpc.own_files(group, group.source, files, tmp_path / "own", RATE)
    assert not source.samefile(judged["source"])
    np.testing.assert_array_equal(sf.read(source)[0], tpc.own_mono(group, group.source, RATE))


def test_own_span_keeps_each_source_variant_audio_after_all_writes(tmp_path):
    _tape(tmp_path)
    group = _member(tmp_path, "g", _scene(RATE, 3 * RATE), {"soft": 0.25, "loud": 0.75, "middle": 0.5})
    files = {"Source": group.renders["soft"], "SOURCE": group.renders["loud"], "source": group.renders["middle"]}
    source, judged = tpc.own_files(group, group.source, files, tmp_path / "own", RATE)
    for name, path in files.items():
        np.testing.assert_array_equal(sf.read(judged[name])[0], tpc.own_mono(group, path, RATE))
    np.testing.assert_array_equal(sf.read(source)[0], tpc.own_mono(group, group.source, RATE))
    assert len({path.name.casefold() for path in [source, *judged.values()]}) == 4


@pytest.mark.parametrize("name", ["con", "CON", "aux", "Com1", "com9", "LPT1", "lpt9"])
def test_candidate_paths_escape_windows_device_names(tmp_path, name):
    path = tpc._candidate_path(tmp_path, name)
    path.write_bytes(b"safe")
    assert path.is_file()
    assert path.name.startswith("_.")


def test_source_preset_keeps_the_cluster_reference(tmp_path, monkeypatch):
    original, incumbent = _tape(tmp_path)
    group = _member(tmp_path, "g", _scene(RATE, 3 * RATE), {"quiet": 0.5})
    group.renders = {"source": group.renders["quiet"]}

    def compare(source, candidate):
        assert not source.samefile(candidate)
        return _verdict(1.0)

    monkeypatch.setattr(judge, "judge", compare)
    tpc.judge_cluster([group], [group.renders["source"]], original, incumbent.path, RATE)


def test_clusters_and_candidates_keep_first_appearance():
    a, b, c = (two_pass.Group((k, "speech"), []) for k in (1, 0, 1))
    a.renders, c.renders = {"cathar": 1, "incumbent": 2}, {"auto_pure_linear": 3, "cathar": 4}
    assert tpc.clusters([a, b, c]) == {1: [a, c], 0: [b]}
    assert tpc.candidates([a, c]) == ["cathar", "auto_pure_linear"]


def test_context_pads_to_the_window_and_moves_the_rest_past_the_tape_start():
    before, after = tpc.context_bounds((RATE, 4 * RATE), 3 * RATE, RATE, 100 * RATE)
    assert before == (0, RATE)
    assert after == (4 * RATE, 4 * RATE + 11 * RATE)
    assert tpc.context_bounds((0, 16 * RATE), 16 * RATE, RATE, 100 * RATE) == ((0, 0), (16 * RATE, 16 * RATE))


def test_resampled_and_fit():
    assert len(tpc.resampled(np.ones(800, np.float32), 8000, 16000)) == 1600
    np.testing.assert_array_equal(tpc.fit(np.ones(3), 5), [1, 1, 1, 0, 0])


def test_incumbent_context_reads_the_render_at_its_own_rate(tmp_path):
    wav = _wav(tmp_path / "i.wav", np.arange(2 * 2 * RATE) / (4.0 * RATE), 2 * RATE)
    data = tpc.incumbent_mono(wav, RATE, RATE + 100, RATE)
    assert len(data) == 100
    assert abs(data[50] - 0.5 - 50 / (2.0 * RATE)) < 0.01


def test_cluster_mates_are_judged_together_and_share_the_winner(tmp_path, monkeypatch):
    original, incumbent = _tape(tmp_path)
    a = _member(tmp_path, "a", _scene(5 * RATE, 9 * RATE), {"cathar": 0.5, "auto_pure_linear": 1.0})
    b = _member(tmp_path, "b", _scene(25 * RATE, 29 * RATE), {"auto_pure_linear": 1.0})
    seen = []
    values = {"incumbent": 2.0, "cathar": 0.2, "auto_pure_linear": 1.9}
    monkeypatch.setattr(judge, "judge", lambda s, r: seen.append((sf.info(str(s)).frames, Path(r).name)) or _verdict(values[Path(r).stem]))
    two_pass._gate_short([a, b], original, incumbent, RATE)
    assert ({length for length, _name in seen}, a.engine, b.engine, b.gain) == ({2 * 6 * RATE + 3 * RATE}, "cathar", "incumbent", 1.0)
    assert not a.pending
    assert not b.pending


def test_a_lone_short_group_is_padded_with_incumbent_context(tmp_path, monkeypatch):
    original, incumbent = _tape(tmp_path)
    a = _member(tmp_path, "a", _scene(5 * RATE, 9 * RATE), {"cathar": 0.5})
    frames = []
    monkeypatch.setattr(judge, "judge", lambda s, r: frames.append(sf.info(str(s)).frames) or _verdict(1.0))
    assert tpc.judge_cluster([a], [a.renders["cathar"]], original, incumbent.path, RATE) == "incumbent"
    assert frames == [15 * RATE, 15 * RATE]
    held, _rate = sf.read(str(next((tmp_path / "a").glob("cluster_*")) / "incumbent.wav"))
    np.testing.assert_allclose(held[: 4 * RATE], 0.05 * np.sin(np.arange(4 * RATE) / 5.0), atol=1e-5)


def test_the_switch_is_off_by_default_and_keeps_the_per_group_gate(tmp_path, monkeypatch):
    from modules import config

    assert config.TWO_PASS_CLUSTER_GATE is False
    with mock.patch.object(tpc, "judge_cluster") as clustered:
        _restored, groups = _incumbent_run(tmp_path, monkeypatch, {"incumbent": 2.0, "auto_pure_linear": 0.2})
    clustered.assert_not_called()
    assert (tmp_path / "two_pass" / "group_00" / "incumbent.wav").exists()
    assert not (tmp_path / "two_pass" / "group_00" / "cluster").exists()
    assert [g["engine"] for g in groups] == ["auto_pure_linear", "auto_pure_linear"]


def test_the_run_gates_short_groups_by_cluster(tmp_path, monkeypatch):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_CLUSTER_GATE", True)
    with mock.patch.object(tpc, "judge_cluster", wraps=tpc.judge_cluster) as gated:
        _restored, groups = _incumbent_run(tmp_path, monkeypatch, {"incumbent": 2.0, "auto_pure_linear": 0.2})
    assert gated.call_count == 2
    assert [g["engine"] for g in groups] == ["auto_pure_linear", "auto_pure_linear"]


def test_the_switch_off_gates_each_group_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_CLUSTER_GATE", False)
    with mock.patch.object(tpc, "judge_cluster") as clustered:
        _incumbent_run(tmp_path, monkeypatch, {"incumbent": 2.0, "auto_pure_linear": 0.2})
    clustered.assert_not_called()


def test_apply_choice_keeps_the_incumbent_without_the_render(tmp_path):
    group = two_pass.Group((0,), [], renders={"cathar": tmp_path / "c.wav"})
    span = _wav(tmp_path / "s.wav", np.ones(10))
    assert two_pass.apply_choice(group, "auto_pure_linear", span, two_pass.Incumbent(span, {"m": 1})) == "incumbent"
    assert group.engine == "incumbent"
    assert group.renders["incumbent"] == span


def test_a_one_scene_tape_never_reaches_the_cluster_gate_and_writes_nothing(tmp_path):
    single = Segmentation(RATE, [_scene(0, 100)], [])
    with mock.patch.object(two_pass, "_segmentation", return_value=single), mock.patch.object(tpc, "judge_cluster") as gated:
        assert two_pass.run("auto", tmp_path, tmp_path / "o.wav", tmp_path / "v.mkv", tmp_path / "out.mkv", 1.0) is False
    gated.assert_not_called()
    assert not (tmp_path / "two_pass").exists()


def _install_cluster_own_refusal(monkeypatch, lines):
    from modules import two_pass_gate_context

    pump = "hiss_pump_db.output.median"
    tape_v = {"incumbent": _verdict(2.0), "cathar": _verdict(0.2)}
    own_v = {
        "incumbent": judge.Verdict({HISS: 2.0, pump: 1.0}, [], 6.0, 1.2),
        "cathar": judge.Verdict({HISS: 0.2, pump: 9.0}, [], 0.6, 1.2),
    }

    def fake(_source, render, tape=None):
        return (own_v if tape is None else tape_v)[Path(render).stem]

    monkeypatch.setattr(
        two_pass_gate_context, "cluster_tapes", lambda *_a: dict.fromkeys(("incumbent", "cathar"), SimpleNamespace(key="t"))
    )
    monkeypatch.setattr(judge, "judge", fake)
    monkeypatch.setattr(tpc, "log_msg", lines.append)


def _cluster_line(lines):
    return next(line for line in lines if "Cluster gate" in line)


def test_cluster_gate_logs_own_context_refusal_instead_of_tie(tmp_path, monkeypatch):
    from modules import gate_text

    original, incumbent = _tape(tmp_path)
    member = _member(tmp_path, "a", _scene(5 * RATE, 9 * RATE), {"cathar": 0.5})
    lines = []
    _install_cluster_own_refusal(monkeypatch, lines)
    choice = tpc.judge_cluster([member], [member.renders["cathar"]], original, incumbent.path, RATE, incumbent)
    gate_line = _cluster_line(lines)
    assert choice == "incumbent"
    assert f"cathar 0.60 {gate_text.OWN_CONTEXT_REFUSED} hiss_pump_db" in gate_line
    assert " tie" not in gate_line
