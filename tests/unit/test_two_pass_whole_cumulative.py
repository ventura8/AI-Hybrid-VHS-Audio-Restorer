"""The cumulative whole-file check (`two_pass_gate_whole_file_cumulative`): provisional groups held until every group is
gated, then read best distance first on the running result against the whole incumbent."""

from pathlib import Path

import numpy as np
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


def _judge(monkeypatch, distances, whole):
    """Group-window verdicts (a provisional PROG trip at each group's `distances` entry); `whole` lists the readings the
    cumulative stitches get, in call order. Returns the judged stems and the cumulative files, in order."""
    seen = []

    def fake(_source, render):
        path = Path(render)
        seen.append(path)
        if path.stem == "inc":
            return judge.Verdict({PROG: 1.0}, [], 5.0, 1.0)
        if path.stem.startswith("cumulative_"):
            return judge.Verdict({PROG: whole.pop(0)}, [], 4.0, 1.0)
        if path.stem == "incumbent":
            return judge.Verdict({PROG: 1.0, PAUSE: 3.0}, [], 6.0, 1.2)
        return judge.Verdict({PROG: 1.6, PAUSE: 0.0}, [], distances[path.parent.name], 1.2)

    monkeypatch.setattr(judge, "judge", fake)
    return seen


def _stems(paths):
    return [path.stem for path in paths]


def _cumulative(paths):
    """The parent folders of the cumulative stitches among `paths`, in order."""
    return [path.parent.name for path in paths if path.stem.startswith("cumulative_")]


def _gate_all(groups, incumbent):
    for group, folder in groups:
        assert two_pass.gate(group, folder / "s.wav", folder, incumbent, RATE) == "incumbent"
    two_pass._gate_short([group for group, _folder in groups], incumbent.original, incumbent, RATE)


def test_groups_are_read_best_first_on_the_running_result(tmp_path, monkeypatch):
    incumbent = _tape(tmp_path, monkeypatch)
    first, second = _group(tmp_path, 0, 0), _group(tmp_path, 1, 3)
    seen = _judge(monkeypatch, {"g0": 0.6, "g1": 0.4}, [1.2, 1.6])
    _gate_all([first, second], incumbent)
    assert _cumulative(seen) == ["g1", "g0"]
    assert [second[0].engine, first[0].engine] == ["cathar", "incumbent"]
    assert not incumbent.deferred
    assert _stems(seen).count("inc") == 1
    data, _rate = sf.read(str(tmp_path / "g0" / "cumulative_cathar.wav"))
    np.testing.assert_allclose(data[_shifted(3)], second[0].gain * 0.2 * TONE[INNER], atol=1e-3)


def test_a_tie_on_distance_goes_by_group_number(tmp_path, monkeypatch):
    incumbent = _tape(tmp_path, monkeypatch)
    groups = [_group(tmp_path, 1, 3), _group(tmp_path, 0, 0)]
    seen = _judge(monkeypatch, {"g0": 0.5, "g1": 0.5}, [1.1, 1.2])
    _gate_all(groups, incumbent)
    assert _cumulative(seen) == ["g0", "g1"]
    assert all(group.engine == "cathar" for group, _folder in groups)


def test_a_gate_win_is_in_the_running_result(tmp_path, monkeypatch):
    incumbent = _tape(tmp_path, monkeypatch)
    won, held, held_folder = _group(tmp_path, 0, 0)[0], *_group(tmp_path, 1, 3)
    won.engine, won.gain = "cathar", 1.0
    _judge(monkeypatch, {"g1": 0.4}, [1.2])
    held_span = two_pass.cut_incumbent(incumbent.path, held, held_folder / "incumbent.wav", RATE)
    incumbent.deferred.append((0.4, 1, held, "cathar", held_span))
    two_pass_whole_gate.resolve([won, held], incumbent, RATE)
    data, _rate = sf.read(str(held_folder / "cumulative_cathar.wav"))
    np.testing.assert_allclose(data[INNER], 0.2 * TONE[INNER], atol=1e-3)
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

    def fake(_source, render):
        seen.append(Path(render).stem)
        return readings[Path(render).stem]

    monkeypatch.setattr(judge, "judge", fake)
    assert two_pass.gate(group, folder / "s.wav", folder, incumbent, RATE) == "cathar"
    assert not incumbent.deferred and "whole_cathar" in seen
    two_pass_whole_gate.resolve([group], incumbent, RATE)
    assert not any(stem.startswith("cumulative_") for stem in seen)


def test_resolve_without_an_incumbent_does_nothing():
    two_pass_whole_gate.resolve([], None, RATE)
