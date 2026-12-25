"""`two_pass_gate_strict`: the incumbent gate on the strict screen's rule (collect.strict_trips), hiss-worse included."""

from pathlib import Path

import yaml

from modules import config, gate_text
from modules.ear import judge

GRID = Path(__file__).resolve().parents[2] / "scripts" / "tune_grids" / "gold_v4.yaml"
HISS = "hiss_prog_excess_db.output.median"
PAUSE_MEDIAN = "hiss_pause_excess_db.output.median"
ALL_BAND = "hiss_prog_excess_all_db.output.median"


def _read(value, **extra):
    """A passing verdict with the hiss under the programme at `value` and `extra` readings."""
    return judge.Verdict({HISS: value, **extra}, [], 3.0 * value, 1.2)


def test_the_strict_hiss_guards_take_the_grid_ranking_ties():
    """The strict hiss guards are the grid's ranked hiss readings at their ties, beside MOVE_GUARDS."""
    ranking = yaml.safe_load(GRID.read_text(encoding="utf-8"))["ranking"]
    for key, (worse, max_move, bound) in judge.STRICT_HISS_GUARDS.items():
        assert (worse, max_move, bound) == ("up", ranking[f"dsp.{key}"]["tie"], None)
        assert key not in judge.MOVE_GUARDS


def test_off_keeps_the_move_guards_and_the_decision(monkeypatch):
    """Off: the move rules are MOVE_GUARDS and a hiss move past its tie still wins."""
    monkeypatch.setattr(config, "TWO_PASS_GATE_STRICT", False)
    assert judge.move_guards() is judge.MOVE_GUARDS
    held = _read(2.0, **{PAUSE_MEDIAN: 1.0, ALL_BAND: 1.0})
    candidate = _read(0.5, **{PAUSE_MEDIAN: 1.3, ALL_BAND: 1.4})
    assert judge.moved_worse(held, candidate) == []
    assert judge.prefer_over(held, {"cathar": candidate}) == "cathar"


def test_on_refuses_a_hiss_move_past_its_tie(monkeypatch):
    """On: a hiss move past its tie inside every bound refuses the group render."""
    monkeypatch.setattr(config, "TWO_PASS_GATE_STRICT", True)
    held = _read(2.0, **{PAUSE_MEDIAN: 1.0, ALL_BAND: 1.0})
    candidate = _read(0.5, **{PAUSE_MEDIAN: 1.4, ALL_BAND: 1.5})
    assert judge.moved_worse(held, candidate) == [ALL_BAND, PAUSE_MEDIAN]
    assert judge.prefer_over(held, {"cathar": candidate}) == judge.INCUMBENT
    assert judge.still_trips(held, candidate, [PAUSE_MEDIAN]) == [PAUSE_MEDIAN]
    assert judge.provisional_trips(held, candidate) == [ALL_BAND, PAUSE_MEDIAN]


def test_on_lets_a_move_inside_the_tie_stand(monkeypatch):
    """On: a hiss move inside its tie still lets the render win."""
    monkeypatch.setattr(config, "TWO_PASS_GATE_STRICT", True)
    held = _read(2.0, **{PAUSE_MEDIAN: 1.0, ALL_BAND: 1.0})
    assert judge.prefer_over(held, {"cathar": _read(0.5, **{PAUSE_MEDIAN: 1.3, ALL_BAND: 1.4})}) == "cathar"


def test_on_shows_the_strict_hiss_guards_in_the_gate_deltas(monkeypatch):
    """The `Gate deltas:` line names a strict hiss reading only with the key on."""
    held = _read(2.0, **{PAUSE_MEDIAN: 1.0})
    candidate = {"cathar": _read(0.5, **{PAUSE_MEDIAN: 1.4})}
    monkeypatch.setattr(config, "TWO_PASS_GATE_STRICT", True)
    assert "hiss_pause_excess_db:" in gate_text.deltas_text(candidate, held)
    monkeypatch.setattr(config, "TWO_PASS_GATE_STRICT", False)
    assert "hiss_pause_excess_db:" not in gate_text.deltas_text(candidate, held)
