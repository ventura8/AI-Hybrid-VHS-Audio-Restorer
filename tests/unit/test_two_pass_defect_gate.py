"""The opt-in defect residual tie-break in the two-pass incumbent gate."""

import json
from pathlib import Path

import numpy as np
import pytest

from modules import config, event_repair, gate_text, two_pass, two_pass_incumbent, two_pass_maps
from modules.ear import defect_residual, judge
from scripts.restoration_quality import reward
from tests.unit.test_two_pass import RATE, _scene, _wav

pytestmark = pytest.mark.usefixtures("renders_by_name")

HISS = "hiss_prog_excess_db.output.median"
PUMP = "hiss_pump_db.output.median"
ROOM = "hiss_room_delta_db.output.median"
SOFT = "hiss_prog_kept_soft_db.output.median"
ALL_BAND = "hiss_prog_excess_all_db.output.median"
SHARED_TRIPS = {PUMP: 15.0, ROOM: -60.0, SOFT: -30.0}
BETTER_TRIPS = {PUMP: 14.0, ROOM: -59.0, SOFT: -29.0}


def _verdict(value):
    return judge.Verdict({HISS: value}, [], 3.0 * value, 1.2)


def _guarded_verdict(value, guarded, **extra):
    readings = {HISS: value, **guarded, **extra}
    return judge.Verdict(readings, judge.trips(readings), 3.0 * value, 1.2)


def _gate_mode(monkeypatch, enabled, strict=False):
    monkeypatch.setattr(config, "TWO_PASS_GATE_DEFECTS", enabled)
    monkeypatch.setattr(config, "TWO_PASS_GATE_STRICT", strict)


def _residual(events, excess):
    kinds = {kind: defect_residual.KindResidual() for kind in defect_residual.KINDS}
    kinds["click"] = defect_residual.KindResidual(excess, events)
    return defect_residual.Residual(kinds)


def _gate_fixture(tmp_path, monkeypatch):
    original = _wav(tmp_path / "inc.wav", np.sin(np.arange(20 * RATE) / 7.0))
    source = _wav(tmp_path / "source.wav", np.sin(np.arange(20 * RATE) / 7.0))
    group = two_pass.Group((0,), [_scene(0, 20 * RATE)], pieces=[(0, 20 * RATE, 0)])
    group.renders["repair"] = _wav(tmp_path / "repair.wav", np.sin(np.arange(20 * RATE) / 7.0))
    verdicts = {"incumbent": _verdict(1.0), "repair": _verdict(1.0)}
    monkeypatch.setattr(judge, "judge", lambda _source, render: verdicts[Path(render).stem])
    return group, source, two_pass.Incumbent(original, {})


def test_key_off_keeps_the_old_tie_choice(tmp_path, monkeypatch):
    """Off preserves the old rule: an ordinary ranking tie keeps the incumbent."""
    group, source, incumbent = _gate_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "TWO_PASS_GATE_DEFECTS", False)
    monkeypatch.setattr(defect_residual, "read_many", lambda *_args: (_ for _ in ()).throw(AssertionError("read")))
    assert two_pass.gate(group, source, tmp_path, incumbent, RATE) == "incumbent"


def test_key_on_allows_a_better_candidate_with_the_incumbents_same_bound_trips(monkeypatch):
    """A shared absolute-bound failure is held against the incumbent, so an otherwise safe ranking win can stand."""
    _gate_mode(monkeypatch, True)
    held = _guarded_verdict(2.0, SHARED_TRIPS)
    candidate = _guarded_verdict(0.5, BETTER_TRIPS)
    assert candidate.trips == held.trips
    assert judge.prefer_over(held, {"repair": candidate}) == "repair"


def test_shared_bound_fallback_is_the_v4_constraint_jitter():
    """The app's fallback stays exactly at the loop's v4 constraint tolerance."""
    assert judge.BOUND_GUARD_JITTER == reward.CONSTRAINT_TIE_EPSILON


def test_key_on_refuses_a_shared_bound_trip_that_moves_worse_beyond_jitter(monkeypatch):
    """A candidate cannot inherit the incumbent's trip and worsen it beyond the v4 constraint jitter."""
    _gate_mode(monkeypatch, True)
    held = _guarded_verdict(2.0, SHARED_TRIPS)
    candidate = _guarded_verdict(0.5, {**BETTER_TRIPS, PUMP: SHARED_TRIPS[PUMP] + 0.02})
    assert candidate.trips == held.trips
    assert judge.prefer_over(held, {"repair": candidate}) == judge.INCUMBENT


def test_key_on_refuses_a_new_bound_trip(monkeypatch):
    """A bound the incumbent kept still excludes a candidate that crosses it."""
    _gate_mode(monkeypatch, True)
    held = _guarded_verdict(2.0, SHARED_TRIPS)
    candidate = _guarded_verdict(0.5, {**BETTER_TRIPS, "balance_top_db.output.median": -1.5})
    assert judge.prefer_over(held, {"repair": candidate}) == judge.INCUMBENT


def test_key_off_still_refuses_a_better_candidate_with_shared_bound_trips(monkeypatch):
    """Off preserves the old absolute-bound refusal exactly."""
    _gate_mode(monkeypatch, False)
    held = _guarded_verdict(2.0, SHARED_TRIPS)
    candidate = _guarded_verdict(0.5, BETTER_TRIPS)
    assert judge.prefer_over(held, {"repair": candidate}) == judge.INCUMBENT


def test_key_on_still_refuses_a_missing_bound_reading(monkeypatch):
    """A candidate may inherit a trip, never lose a bound reading the incumbent had."""
    _gate_mode(monkeypatch, True)
    held = _guarded_verdict(2.0, SHARED_TRIPS)
    candidate = _guarded_verdict(0.5, {PUMP: 14.0, SOFT: -29.0})
    assert judge.prefer_over(held, {"repair": candidate}) == judge.INCUMBENT


def test_strict_gate_still_applies_after_shared_bound_trips_are_allowed(monkeypatch):
    """The strict hiss move remains an independent refusal on top of shared-bound eligibility."""
    _gate_mode(monkeypatch, True, strict=True)
    held = _guarded_verdict(2.0, SHARED_TRIPS, **{ALL_BAND: 1.0})
    candidate = _guarded_verdict(0.5, BETTER_TRIPS, **{ALL_BAND: 1.5})
    assert judge.prefer_over(held, {"repair": candidate}) == judge.INCUMBENT


def test_shared_bound_trips_can_reach_the_defect_tie_break(monkeypatch):
    """A safe shared trip still needs, and may win through, the mapped-defect tie-break."""
    _gate_mode(monkeypatch, True)
    held = _guarded_verdict(1.0, SHARED_TRIPS)
    candidate = _guarded_verdict(1.0, BETTER_TRIPS)
    scores = {"incumbent": _residual(1, 10.0), "repair": _residual(0, 0.0)}
    normal = judge.prefer_over(held, {"repair": candidate})
    assert gate_text.gate_reason(candidate, held) == ""
    assert two_pass_incumbent._defect_pick(scores, (held, {"repair": candidate}), normal) == "repair"


def test_key_on_lets_a_safe_whole_event_repair_break_the_tie_and_logs_it(tmp_path, monkeypatch):
    """On, one safely removed audible event breaks a ranking tie and is logged once."""
    group, source, incumbent = _gate_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "TWO_PASS_GATE_DEFECTS", True)
    monkeypatch.setattr(
        defect_residual,
        "read_many",
        lambda *_args: {"incumbent": _residual(1, 10.0), "repair": _residual(0, 0.0)},
    )
    lines = []
    monkeypatch.setattr(two_pass_incumbent, "log_msg", lines.append)
    assert two_pass.gate(group, source, tmp_path, incumbent, RATE) == "repair"
    assert len([line for line in lines if "Defect residuals:" in line]) == 1


def test_an_existing_ranking_win_keeps_priority_over_a_defect_tie_break(tmp_path, monkeypatch):
    """A normal hiss-ranking win takes priority over another candidate's defect repair."""
    group, source, incumbent = _gate_fixture(tmp_path, monkeypatch)
    group.renders["hiss"] = _wav(tmp_path / "hiss.wav", np.sin(np.arange(20 * RATE) / 7.0))
    verdicts = {"incumbent": _verdict(2.0), "repair": _verdict(2.0), "hiss": _verdict(0.1)}
    monkeypatch.setattr(judge, "judge", lambda _source, render: verdicts[Path(render).stem])
    monkeypatch.setattr(config, "TWO_PASS_GATE_DEFECTS", True)
    monkeypatch.setattr(
        defect_residual,
        "read_many",
        lambda *_args: {
            "incumbent": _residual(1, 10.0),
            "repair": _residual(0, 0.0),
            "hiss": _residual(1, 10.0),
        },
    )
    assert two_pass.gate(group, source, tmp_path, incumbent, RATE) == "hiss"


def test_gate_map_is_scoring_only_and_contains_each_supported_source_event(tmp_path, monkeypatch):
    """The switch maps every scored kind plus clip but changes no render fingerprint."""
    monkeypatch.setattr(config, "TWO_PASS_GATE_DEFECTS", True)
    events = [
        {"type": kind, "start": RATE, "end": RATE + 10, "channel": None, "severity": 1.0, "meta": {}} for kind in defect_residual.MAP_KINDS
    ]
    document = {"version": 2, "sample_rate": RATE, "events": events}
    (tmp_path / event_repair.DEFECT_MAP_NAME).write_text(json.dumps(document), encoding="utf-8")
    original = _wav(tmp_path / "o.wav", np.zeros(2 * RATE))
    group = two_pass.Group(("k",), [_scene(0, 2 * RATE)])
    two_pass_maps.set_group_maps(tmp_path / "two_pass", original, group, (RATE, 0))
    assert {event["type"] for event in group.gate_defect_map["events"]} == defect_residual.MAP_KINDS
    assert two_pass_maps.stamp_maps(group) == []
