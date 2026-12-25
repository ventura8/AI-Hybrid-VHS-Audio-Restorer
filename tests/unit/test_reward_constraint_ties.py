"""Constraint ties: a move inside a constraint's tie (grid tie, jitter floor or the epsilon) never trips it."""

from scripts.restoration_quality import reward as rw

TOP = "dsp.balance_top_db.output.median"
HISS = "dsp.hiss_prog_excess_db.output.median"
MARGIN = "dsp.hiss_pause_margin_db.delta.tail"


def test_float_noise_never_trips_past_the_bound_a_real_move_does():
    """Past the bound any worse move used to trip; a re-render's float noise ties, a real move still trips."""
    rule = rw.Constraint("down", max_move=0.25, bound=-1.0, tie=0.0003)
    assert not rule.trips(-3.0 - 7.7e-07, -3.0)
    assert not rule.trips(-3.0 - 1e-6, -3.0)
    assert rule.trips(-3.0 - 0.02, -3.0)
    assert not rw.Constraint("down", max_move=0.25, bound=-1.0).trips(-3.0 - 1e-9, -3.0)


def test_a_wide_jitter_tie_never_creeps_past_the_bound():
    """Each step inside the tie; the step that lands more than max_move past the bound trips."""
    rule = rw.Constraint("down", max_move=0.05, bound=-27.0, tie=0.0746)
    incumbent, tripped = -26.96, []
    for _ in range(4):
        candidate = incumbent - 0.07
        tripped.append(rule.trips(candidate, incumbent))
        if not tripped[-1]:
            incumbent = candidate
    assert tripped == [False, True, True, True]
    assert incumbent == -26.96 - 0.07


def test_inside_the_limit_the_wider_tie_forgives():
    """Inside max_move past the bound a move within the wider tie ties; past it the epsilon alone forgives."""
    rule = rw.Constraint("up", max_move=3.0, bound=12.0, tie=0.5)
    assert [rule.trips(11.0, 10.0), rule.trips(14.9, 14.6), rule.trips(15.2, 14.6)] == [False, False, True]
    narrow = rw.Constraint("up", max_move=0.1, bound=12.0, tie=0.5)
    assert [narrow.trips(12.05, 11.0), narrow.trips(12.05, 11.7)] == [True, False]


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
