"""The whole-tape check's step down: a refused region takes its next version that won its own gate, then the incumbent."""

from types import SimpleNamespace

import pytest

from modules import two_pass, two_pass_whole_gate
from modules.ear import judge

PROG = "hiss_prog_excess_db.output.median"
PUMP = "hiss_pump_db.output.median"


@pytest.fixture(name="incumbent")
def _incumbent(tmp_path, monkeypatch):
    monkeypatch.setattr(two_pass, "level_gain", lambda *_a: 1.0)
    monkeypatch.setattr(two_pass_whole_gate, "stitch_groups", lambda *_a: "blend.wav")
    return two_pass.Incumbent(tmp_path / "inc.wav", {}, "auto_pure_linear", original=tmp_path / "orig.wav", folder=tmp_path)


def _verdict(readings):
    return judge.Verdict(readings, judge.trips(readings), judge.distance(readings, False)[0], 0.0, False)


def _region(incumbent, margins, winners, engine):
    group = two_pass.Group((1,), [])
    group.number, group.engine = 1, engine
    group.renders.update({name: f"{name}.wav" for name in margins})
    incumbent.margins[id(group)] = (margins, "span.wav")
    incumbent.winners[id(group)] = winners
    return group


def _settle(monkeypatch, incumbent, group, pumps):
    monkeypatch.setattr(judge, "judge", lambda _s, render: _verdict({PUMP: pumps.pop(0) if render == "blend.wav" else 0.0}))
    two_pass_whole_gate.settle([group], incumbent, 44100)
    return group.engine


MARGINS = {"deep": 9.0, "refused": 7.0, "middle": 6.0, "light": 3.0}


@pytest.mark.parametrize(
    "pumps, left",
    [([0.0], "deep"), ([9.0, 0.0], "middle"), ([9.0, 9.0, 0.0], "light"), ([9.0, 9.0, 9.0], "incumbent")],
)
def test_a_refused_region_steps_down_its_own_winners(incumbent, monkeypatch, pumps, left):
    group = _region(incumbent, MARGINS, {"deep", "middle", "light"}, "deep")
    assert _settle(monkeypatch, incumbent, group, pumps) == left


def test_an_unread_margin_goes_straight_to_the_incumbent(incumbent, monkeypatch):
    group = _region(incumbent, {**MARGINS, "deep": float("nan")}, {"middle"}, "deep")
    assert _settle(monkeypatch, incumbent, group, [9.0]) == "incumbent"


def test_only_versions_no_check_refused_and_that_win_are_next_choices(incumbent):
    held = _verdict({PROG: 20.0, PUMP: 0.0})
    verdicts = {name: _verdict({PROG: value, PUMP: 0.0}) for name, value in (("a", 5.0), ("b", 5.0), ("c", 20.0))}
    group = SimpleNamespace(renders=dict.fromkeys(verdicts))
    two_pass_whole_gate.remember(incumbent, group, (held, verdicts), None, ("a", "c"))
    assert incumbent.winners[id(group)] == {"a"}
    assert set(incumbent.margins[id(group)][0]) == set(verdicts)
