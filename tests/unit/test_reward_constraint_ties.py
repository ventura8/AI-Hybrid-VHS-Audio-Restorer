"""Constraint ties: a move inside a constraint's tie (grid tie, jitter floor or the epsilon) never trips it."""

from scripts.restoration_quality import reward as rw

TOP = "dsp.balance_top_db.output.median"
HISS = "dsp.hiss_prog_excess_db.output.median"
MARGIN = "dsp.hiss_pause_margin_db.delta.tail"


def test_a_move_inside_the_constraint_tie_never_trips_even_past_the_bound():
    """Past the bound any worse move used to trip; float noise inside the tie now ties, a real move still trips."""
    rule = rw.Constraint("down", max_move=0.25, bound=-1.0, tie=0.0003)
    assert not rule.trips(-3.0 - 7.7e-07, -3.0)
    assert rule.trips(-3.0 - 0.008, -3.0)
    assert not rw.Constraint("down", max_move=0.25, bound=-1.0).trips(-3.0, -3.0)
    assert rw.Constraint("down", max_move=0.25, bound=-1.0).trips(-3.0 - 1e-9, -3.0)


def test_without_a_bound_the_larger_of_max_move_and_tie_limits_the_move():
    assert not rw.Constraint("up", max_move=0.4, tie=0.4).trips(1.4, 1.0)
    assert rw.Constraint("up", max_move=0.4, tie=0.4).trips(3.28, 1.0)
    assert not rw.Constraint("up", max_move=0.0, tie=0.5).trips(1.4, 1.0)


def test_a_constraint_tie_is_the_grid_tie_or_the_jitter_floor_else_the_epsilon():
    ranking = {HISS: {"target": 0.0, "family": "hiss", "tie": 0.4}}
    assert rw.constraint_tie(HISS, ranking, {HISS: 0.1}) == 0.4
    assert rw.constraint_tie(TOP, ranking, {TOP: 0.0002}) == 0.0002
    assert rw.constraint_tie(MARGIN, ranking, {}) == rw.CONSTRAINT_TIE_EPSILON
    assert rw.constraint_tie(MARGIN, {MARGIN: "not a spec"}, None) == rw.CONSTRAINT_TIE_EPSILON


def test_with_constraint_ties_sets_every_tie_and_keeps_the_limits():
    rules = rw.with_constraint_ties({TOP: rw.Constraint("down", 0.25, -1.0)}, None, {TOP: 0.0002})
    assert rules[TOP] == rw.Constraint("down", 0.25, -1.0, 0.0002)
    assert "tie 0.0002" in rules[TOP].describe(-3.1, -3.0)
