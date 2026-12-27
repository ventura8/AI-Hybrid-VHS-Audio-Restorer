"""The cumulative whole-file check (`two_pass_gate_whole_file_cumulative`): provisional groups held until every group is
gated, then read best distance first on the running result against the whole incumbent."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from modules import two_pass, two_pass_whole_gate
from modules.ear import judge
from tests.unit.test_two_pass import RATE, _scene, _wav

PROG = "hiss_prog_excess_db.output.median"
PAUSE = "hiss_pause_excess_db.output.tail"
TONE = np.sin(np.arange(6 * RATE) / 5.0)
INNER = slice(RATE // 2, 3 * RATE // 2)


def _shifted(seconds):
    """`INNER` moved `seconds` later on the tape."""
    return slice(INNER.start + seconds * RATE, INNER.stop + seconds * RATE)


def _tape(tmp_path, monkeypatch, cumulative=True):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_GATE_WHOLE_FILE_CHECK", True)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_JUDGE_OWN_SPAN", False)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_REGION_SELECT", False)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_GATE_WHOLE_FILE_CUMULATIVE", cumulative)
    original = _wav(tmp_path / "orig.wav", 0.1 * TONE)
    return two_pass.Incumbent(_wav(tmp_path / "inc.wav", 0.4 * TONE), {}, original=original)


def _group(tmp_path, number, start):
    folder = tmp_path / f"g{number}"
    folder.mkdir()
    group = two_pass.Group((number,), [_scene(start * RATE, (start + 2) * RATE)], pieces=[(start * RATE, (start + 2) * RATE, 0)])
    group.number, group.engine = number, "cathar"
    group.renders["cathar"] = _wav(folder / "cathar.wav", 0.2 * TONE[: 2 * RATE])
    return group, folder


def _judge(monkeypatch, distances, whole, wins=()):
    """Group-window verdicts (a provisional PROG trip at each group's `distances` entry, a plain win for the folders in
    `wins`); `whole` lists the readings the cumulative stitches get, in call order. Returns the judged paths, in order,
    and each cumulative stitch's audio by folder, read when it was judged."""
    seen, stitched = [], {}

    def fake(_source, render, _tape=None):
        path = Path(render)
        seen.append(path)
        if path.stem == "inc":
            return judge.Verdict({PROG: 1.0}, [], 5.0, 1.0)
        if path.stem.startswith("cumulative_"):
            stitched[path.parent.name] = sf.read(str(path))[0]
            return judge.Verdict({PROG: whole.pop(0)}, [], 4.0, 1.0)
        if path.stem == "incumbent":
            return judge.Verdict({PROG: 1.0, PAUSE: 3.0}, [], 6.0, 1.2)
        prog = 1.1 if path.parent.name in wins else 1.6
        return judge.Verdict({PROG: prog, PAUSE: 0.0}, [], distances[path.parent.name], 1.2)

    monkeypatch.setattr(judge, "judge", fake)
    return seen, stitched


def _stems(paths):
    return [path.stem for path in paths]


def _cumulative(paths):
    """The parent folders of the cumulative stitches among `paths`, in order."""
    return [path.parent.name for path in paths if path.stem.startswith("cumulative_")]


def _assert_cleaned(tmp_path):
    assert not list(tmp_path.glob("g*/cumulative_*.wav"))


def _assert_logged(out, lines):
    assert all(line in out for line in lines)


def _gate_all(groups, incumbent):
    for group, folder in groups:
        assert two_pass.gate(group, folder / "s.wav", folder, incumbent, RATE) == "incumbent"
    two_pass._gate_short([group for group, _folder in groups], incumbent.original, incumbent, RATE)


def test_groups_are_read_best_first_on_the_running_result(tmp_path, monkeypatch):
    incumbent = _tape(tmp_path, monkeypatch)
    first, second = _group(tmp_path, 0, 0), _group(tmp_path, 1, 3)
    seen, stitched = _judge(monkeypatch, {"g0": 0.6, "g1": 0.4}, [1.2, 1.6])
    _gate_all([first, second], incumbent)
    assert _cumulative(seen) == ["g1", "g0"]
    assert [second[0].engine, first[0].engine] == ["cathar", "incumbent"]
    assert not incumbent.deferred
    assert _stems(seen).count("inc") == 1
    _assert_cleaned(tmp_path)
    np.testing.assert_allclose(stitched["g0"][_shifted(3)], second[0].gain * 0.2 * TONE[INNER], atol=1e-3)


def test_a_tie_on_distance_goes_by_group_number(tmp_path, monkeypatch):
    incumbent = _tape(tmp_path, monkeypatch)
    groups = [_group(tmp_path, 1, 3), _group(tmp_path, 0, 0)]
    seen, _stitched = _judge(monkeypatch, {"g0": 0.5, "g1": 0.5}, [1.1, 1.2])
    _gate_all(groups, incumbent)
    assert _cumulative(seen) == ["g0", "g1"]
    assert all(group.engine == "cathar" for group, _folder in groups)


def test_a_gate_win_is_in_the_running_result(tmp_path, monkeypatch):
    incumbent = _tape(tmp_path, monkeypatch)
    won, held, held_folder = _group(tmp_path, 0, 0)[0], *_group(tmp_path, 1, 3)
    won.engine, won.gain = "cathar", 1.0
    _seen, stitched = _judge(monkeypatch, {"g1": 0.4}, [1.2])
    held_span = two_pass.cut_incumbent(incumbent.path, held, held_folder / "incumbent.wav", RATE)
    incumbent.deferred.append((0.4, 1, held, "cathar", held_span))
    two_pass_whole_gate.resolve([won, held], incumbent, RATE)
    np.testing.assert_allclose(stitched["g1"][INNER], 0.2 * TONE[INNER], atol=1e-3)
    assert held.engine == "cathar"


def test_off_the_check_decides_each_group_at_once(tmp_path, monkeypatch):
    incumbent = _tape(tmp_path, monkeypatch, cumulative=False)
    group, folder = _group(tmp_path, 0, 0)
    readings = {
        "incumbent": judge.Verdict({PROG: 1.0, PAUSE: 3.0}, [], 6.0, 1.2),
        "cathar": judge.Verdict({PROG: 1.6, PAUSE: 0.0}, [], 0.6, 1.2),
        "inc": judge.Verdict({PROG: 1.0}, [], 5.0, 1.0),
        "whole_cathar": judge.Verdict({PROG: 1.1}, [], 4.0, 1.0),
    }
    seen = []

    def fake(_source, render, _tape=None):
        seen.append(Path(render).stem)
        return readings[Path(render).stem]

    monkeypatch.setattr(judge, "judge", fake)
    assert two_pass.gate(group, folder / "s.wav", folder, incumbent, RATE) == "cathar"
    assert not incumbent.deferred
    assert "whole_cathar" in seen
    two_pass_whole_gate.resolve([group], incumbent, RATE)
    assert not any(stem.startswith("cumulative_") for stem in seen)


def test_resolve_without_an_incumbent_does_nothing():
    two_pass_whole_gate.resolve([], None, RATE)


def test_a_plain_gate_win_is_held_and_read_on_the_running_result(tmp_path, monkeypatch):
    incumbent = _tape(tmp_path, monkeypatch)
    won, folder = _group(tmp_path, 0, 0)
    seen, _stitched = _judge(monkeypatch, {"g0": 0.5}, [1.6], wins={"g0"})
    _gate_all([(won, folder)], incumbent)
    assert _cumulative(seen) == ["g0"]
    assert won.engine == "incumbent"


def test_an_unread_distance_is_read_last(tmp_path, monkeypatch):
    incumbent = _tape(tmp_path, monkeypatch)
    groups = [_group(tmp_path, 0, 0), _group(tmp_path, 1, 3)]
    seen, _stitched = _judge(monkeypatch, {"g0": float("nan"), "g1": 0.9}, [1.1, 1.2])
    _gate_all(groups, incumbent)
    assert _cumulative(seen) == ["g1", "g0"]


def test_the_stitch_is_removed_when_the_judge_fails(tmp_path, monkeypatch):
    incumbent = _tape(tmp_path, monkeypatch)
    group, folder = _group(tmp_path, 0, 0)
    _judge(monkeypatch, {"g0": 0.4}, [])
    span = two_pass.cut_incumbent(incumbent.path, group, folder / "incumbent.wav", RATE)
    incumbent.deferred.append((0.4, 0, group, "cathar", span))
    with pytest.raises(IndexError):
        two_pass_whole_gate.resolve([group], incumbent, RATE)
    assert not (folder / "cumulative_cathar.wav").exists()


def test_an_accepted_plain_win_takes_its_level_gain(tmp_path, monkeypatch, capsys):
    incumbent = _tape(tmp_path, monkeypatch)
    won, folder = _group(tmp_path, 0, 0)
    _judge(monkeypatch, {"g0": 0.5}, [1.1], wins={"g0"})
    _gate_all([(won, folder)], incumbent)
    assert won.engine == "cathar"
    assert won.gain == pytest.approx(two_pass.level_gain(folder / "incumbent.wav", won.renders["cathar"]))
    _assert_logged(
        capsys.readouterr().out, ["Incumbent gate: held for the cumulative check", "Cumulative whole-file check of G0 cathar: kept"]
    )


def test_the_held_list_is_cleared_when_a_read_fails(tmp_path, monkeypatch):
    incumbent = _tape(tmp_path, monkeypatch)
    group, folder = _group(tmp_path, 0, 0)
    _judge(monkeypatch, {"g0": 0.4}, [])
    span = two_pass.cut_incumbent(incumbent.path, group, folder / "incumbent.wav", RATE)
    incumbent.deferred.append((0.4, 0, group, "cathar", span))
    with pytest.raises(IndexError):
        two_pass_whole_gate.resolve([group], incumbent, RATE)
    assert not incumbent.deferred


def test_a_stitch_that_stays_warns_instead_of_failing(tmp_path, monkeypatch):
    monkeypatch.setattr(two_pass_whole_gate.time, "sleep", lambda _s: None)

    def stuck(_self, missing_ok=False):
        raise PermissionError(missing_ok)

    monkeypatch.setattr(Path, "unlink", stuck)
    assert not two_pass_whole_gate._remove_stitch(tmp_path / "cumulative_cathar.wav", attempts=2)
