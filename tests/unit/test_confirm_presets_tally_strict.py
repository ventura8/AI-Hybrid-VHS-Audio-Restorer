"""Strict tally edge cases (`scripts/confirm_presets_tally.py`): already-broken bounds, unread S, lost hiss."""

import json

from scripts import confirm_presets_tally as tally
from scripts.restoration_quality import reward

GRID = {
    "constraints": {
        "dsp.hiss_pump_db.output.median": {"worse": "up", "max_move": 3.0, "bound": 12.0},
        "dsp.balance_tilt_db_oct.output.median": {"worse": "down", "bound": -2.25},
        "dsp.kept_hf_db.output.median": {"worse": "down", "max_move": 1.0},
        "dsp.hiss_prog_excess_db.output.median": {"worse": "up", "max_move": 0.4},
    },
    "ranking": {
        "dsp.hiss_prog_excess_db.output.median": {"tie": 0.4},
        "dsp.hiss_prog_excess_all_db.output.median": {"tie": 0.45},
        "dsp.balance_tilt_db_oct.output.median": {},
    },
}


def _agg(**values):
    out = {}
    for key, value in values.items():
        name, side, stat = key.rsplit(".", 2)
        out.setdefault(name, {}).setdefault(side, {})[stat] = value
    return out


def _report(tmp_path, name, base, new):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"variants": {"S": {"aggregate": base}, "P": {"aggregate": new}}}), encoding="utf-8")
    return path


def test_worsening_past_an_already_broken_bound_trips_beyond_jitter(tmp_path):
    """Both bound-only and dual constraints trip when S already broke bound and P worsens past jitter."""
    base = _agg(**{"dsp.hiss_pump_db.output.median": 13.0, "dsp.balance_tilt_db_oct.output.median": -3.0})
    worse = _agg(**{"dsp.hiss_pump_db.output.median": 13.5, "dsp.balance_tilt_db_oct.output.median": -3.02})
    within = _agg(**{"dsp.hiss_pump_db.output.median": 13.005, "dsp.balance_tilt_db_oct.output.median": -3.005})
    better = _agg(**{"dsp.hiss_pump_db.output.median": 12.5, "dsp.balance_tilt_db_oct.output.median": -2.8})
    assert tally.strict_trips(_report(tmp_path, "worse", base, worse), GRID)[0] == {
        "dsp.hiss_pump_db.output.median": [13.0, 13.5],
        "dsp.balance_tilt_db_oct.output.median": [-3.0, -3.02],
    }
    assert tally.strict_trips(_report(tmp_path, "within", base, within), GRID)[0] == {}
    assert tally.strict_trips(_report(tmp_path, "better", base, better), GRID)[0] == {}


def test_already_broken_bound_reuses_reward_constraint_tie(tmp_path):
    """A bounded constraint whose key carries a ranking tie uses `reward.constraint_tie` as its jitter."""
    key = "dsp.hiss_prog_margin_db.output.median"
    grid = {"constraints": {key: {"worse": "up", "bound": 0.35}}, "ranking": {key: {"tie": 0.4}}}
    assert reward.constraint_tie(key, grid["ranking"]) == 0.4
    assert tally.strict_trips(_report(tmp_path, "in", _agg(**{key: 1.0}), _agg(**{key: 1.35})), grid)[0] == {}
    assert tally.strict_trips(_report(tmp_path, "out", _agg(**{key: 1.0}), _agg(**{key: 1.45})), grid)[0] == {key: [1.0, 1.45]}


def test_unread_s_trips_when_p_crosses_a_bound_only(tmp_path):
    """When S lacks a constraint reading, P trips if it crosses a bound and passes inside or without one."""
    base = _agg()
    broken = _agg(**{"dsp.balance_tilt_db_oct.output.median": -2.5, "dsp.kept_hf_db.output.median": -5.0})
    safe = _agg(**{"dsp.balance_tilt_db_oct.output.median": -1.0, "dsp.hiss_pump_db.output.median": 10.0})
    assert tally.strict_trips(_report(tmp_path, "broken", base, broken), GRID) == (
        {"dsp.balance_tilt_db_oct.output.median": [None, -2.5]},
        {},
    )
    assert tally.strict_trips(_report(tmp_path, "safe", base, safe), GRID) == ({}, {})


def test_lost_ranked_hiss_reading_trips_while_keeping_return_shape(tmp_path):
    """A ranked hiss reading S had and P lost trips in `trips`, leaving `hiss` numeric for summaries."""
    key = "dsp.hiss_prog_excess_all_db.output.median"
    report = _report(tmp_path, "lost", _agg(**{key: 1.5}), _agg())
    trips, hiss = tally.strict_trips(report, GRID)
    assert trips == {key: [1.5, None]}
    assert hiss == {}
    assert tally.local_summary({"a": {"trips": trips, "hiss": hiss}}, 1) == {
        "scored": 1,
        "of": 1,
        "tripped": 1,
        "hiss_worse": 0,
        "unread": 0,
    }


def test_reading_filters_infinite_values():
    assert tally.reading({"dsp.x": {"output": {"median": float("inf")}}}, "dsp.x.output.median") is None
    assert tally.reading({"dsp.x": {"output": {"median": float("-inf")}}}, "dsp.x.output.median") is None
