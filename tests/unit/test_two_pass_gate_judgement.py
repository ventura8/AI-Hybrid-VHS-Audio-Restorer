"""The region gate's judgement: the whole tape's hiss context, gate ties, defect damage and the blended tape's check."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from modules import config, gate_text, two_pass, two_pass_cluster, two_pass_gate_context, two_pass_incumbent, two_pass_whole_gate
from modules.ear import defect_damage, defect_residual, hiss_floor, judge, judge_memo, judge_tape
from tests.unit.test_two_pass import RATE, _scene, _wav

pytestmark = pytest.mark.usefixtures("renders_by_name")

PROG = "hiss_prog_excess_db.output.median"
PUMP = "hiss_pump_db.output.median"
DEPTH = "pause_depth_db.delta.median"
MOD = "gap_mod_dist_db.output.median"
TONE = 0.3 * np.sin(np.arange(40 * RATE) / 7.0)


@pytest.fixture(autouse=True)
def _planned(monkeypatch):
    for name in ("REGION_SELECT", "JUDGE_OWN_SPAN", "GATE_TAPE_CONTEXT", "GATE_STRICT", "GATE_DEFECTS"):
        monkeypatch.setattr(config, f"TWO_PASS_{name}", True)
    judge_memo.clear()
    yield
    judge_memo.clear()


def _verdict(readings, music=False):
    return judge.Verdict(readings, judge.trips(readings), judge.distance(readings, music)[0], 0.0, music)


def _residual(kind, events, excess):
    kinds = {name: defect_residual.KindResidual() for name in defect_residual.KINDS}
    return defect_residual.Residual({**kinds, kind: defect_residual.KindResidual(excess, events)})


def _incumbent(tmp_path, **alternates):
    original = _wav(tmp_path / "orig.wav", TONE)
    paths = {name: _wav(tmp_path / f"alt_{name}.wav", scale * TONE) for name, scale in alternates.items()}
    return two_pass.Incumbent(_wav(tmp_path / "inc.wav", 0.5 * TONE), {"mode": "x"}, original=original, alternates=paths)


def _tape_side(**changes):
    values = {"rate": RATE, "profile": {"brickwall_hz": 9000.0}, "anchor": "anchor", "loud_db": -20.0, "digest": "d", **changes}
    return judge_tape.TapeSide(judge_tape.TapeSource(**values), -30.0)


# The whole tape's context.


def test_a_span_is_read_on_its_tapes_context():
    context = judge_tape.context(_tape_side(), RATE, 6.0)
    assert (context.anchor, context.top_hz) == ("anchor", 9000.0)
    assert (context.src_loud_db, context.out_loud_db) == (-20.0, -24.0)
    assert context.src_spl_db == hiss_floor.L_CRIT_DB + 20.0


def test_another_rate_or_no_tape_reads_the_file_alone():
    assert judge_tape.context(None, RATE, 0.0) is None
    assert judge_tape.context(_tape_side(rate=2 * RATE), RATE, 0.0) is None


def test_the_verdict_memo_tells_two_tapes_apart(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(judge, "_judged_handed", lambda pair, rate, allocate, tape: seen.append(tape) or judge.Verdict())
    source, render = _wav(tmp_path / "s.wav", TONE), _wav(tmp_path / "r.wav", 0.5 * TONE)
    for tape in (None, _tape_side(), _tape_side(), _tape_side(digest="other")):
        judge.judge(source, render, tape)
    assert [tape and tape.source.digest for tape in seen] == [None, "d", "other"]


def test_the_tape_is_read_once_and_its_side_carries_the_gain(tmp_path, monkeypatch):
    reads, real = [], judge._source_side
    monkeypatch.setattr(judge, "_source_side", lambda mono, rate: reads.append(1) or real(mono, rate))
    incumbent = _incumbent(tmp_path)
    plain = judge_tape.side(incumbent.original, incumbent.path)
    louder = judge_tape.side(incumbent.original, incumbent.path, 3.0)
    assert len(reads) == 1
    assert louder.out_loud_db == pytest.approx(plain.out_loud_db + 3.0)
    assert plain.source.loud_db - plain.out_loud_db == pytest.approx(6.02, abs=0.01)


def test_each_candidate_is_read_at_the_level_it_ships_at(tmp_path):
    # The planned tape is louder than the incumbent as a whole, but its cut here is the incumbent's own samples.
    incumbent = _incumbent(tmp_path, planned_apl=0.9)
    span = _wav(tmp_path / "span.wav", 0.5 * TONE[: 20 * RATE])
    renders = {"region_planned_apl": span, "cathar": _wav(tmp_path / "c.wav", 0.25 * TONE[: 20 * RATE])}
    sides = two_pass_gate_context.tapes(incumbent, renders, span)
    held = sides["incumbent"].out_loud_db
    assert sides["region_planned_apl"].key == sides["incumbent"].key
    # It is brought up to the span's level, so at its own level its tape is as much quieter as it is.
    assert sides["cathar"].out_loud_db == pytest.approx(held - 6.02, abs=0.01)


def test_the_key_off_or_no_tape_gives_no_context(tmp_path, monkeypatch):
    incumbent = _incumbent(tmp_path)
    assert not two_pass_gate_context.tapes(SimpleNamespace(original=None), {}, incumbent.path)
    assert not two_pass_gate_context.tapes(None, {}, incumbent.path)
    monkeypatch.setattr(config, "TWO_PASS_GATE_TAPE_CONTEXT", False)
    assert not two_pass_gate_context.tapes(incumbent, {}, incumbent.path)


@pytest.mark.parametrize("on, second", [(True, 0.5), (False, 0.25)])
def test_a_clusters_members_are_joined_at_the_level_they_ship_at(tmp_path, monkeypatch, on, second):
    monkeypatch.setattr(config, "TWO_PASS_GATE_TAPE_CONTEXT", on)
    incumbent = _incumbent(tmp_path)
    span = _wav(tmp_path / "span.wav", 0.5 * TONE[: 10 * RATE])
    members = [two_pass.Group((0,), [_scene(0, 10 * RATE)], pieces=[(0, 10 * RATE, 0)]) for _ in range(2)]
    members[1].renders["cathar"] = _wav(tmp_path / "c.wav", 0.25 * TONE[: 10 * RATE])
    empty = [np.zeros(0, np.float32)] * 4
    names = ["incumbent", "cathar"]
    files = two_pass_cluster._cluster_files(members, [span, span], RATE, empty, (tmp_path, incumbent), names)
    halves = np.split(sf.read(str(files["cathar"]))[0], 2)
    assert [np.abs(half).max() for half in halves] == pytest.approx([0.15, 0.3 * second], abs=1e-3)


def test_a_clusters_files_share_the_incumbents_level(tmp_path):
    sides = two_pass_gate_context.cluster_tapes(_incumbent(tmp_path), ["incumbent", "cathar"])
    assert sides["cathar"].key == sides["incumbent"].key
    assert not two_pass_gate_context.cluster_tapes(None, ["cathar"])


# Gate ties and the minimum margin.


@pytest.mark.parametrize("reading, held, moved", [(MOD, 12.0, 10.7), (DEPTH, 40.0, 39.6)])
def test_a_copys_scatter_never_wins_without_a_hiss_reading(monkeypatch, reading, held, moved):
    incumbent, candidate = _verdict({reading: held}), _verdict({reading: moved})
    assert judge.prefer_over(incumbent, {"copy": candidate}) == "incumbent"
    monkeypatch.setattr(config, "TWO_PASS_GATE_STRICT", False)
    assert judge.prefer_over(incumbent, {"copy": candidate}) == "copy"


def test_a_real_gain_past_the_tie_still_wins():
    assert judge.prefer_over(_verdict({MOD: 18.0}), {"clean": _verdict({MOD: 10.0})}) == "clean"


def test_a_tie_inside_both_dead_zones_is_not_charged():
    sides = [{MOD: 5.0, DEPTH: 40.0}, {MOD: 6.0, DEPTH: 39.0}]
    weight = judge.RANKING[DEPTH][3] / judge.RANKING[DEPTH][2]
    assert judge._gate_tie(sides, False) == pytest.approx(judge.GATE_TIES[DEPTH] * weight)


def test_the_gates_tie_does_not_widen_the_defect_tie_break():
    held, worse = _verdict({DEPTH: 40.0}), _verdict({DEPTH: 40.4})
    assert judge._pair_scores(held, worse)[2:] == (0.0, pytest.approx(0.45))
    assert not judge.ties_over(held, {"repaired": worse})
    assert judge.ties_over(held, {"repaired": held}) == ["repaired"]


def test_an_unread_candidate_has_no_margin():
    assert judge.margin_over(_verdict({MOD: 18.0}), judge.Verdict()) is None


# Hiss the incumbent did not read, and a reading already past its bound.


def test_hiss_the_incumbent_did_not_read_is_a_trip():
    held, hissy = _verdict({MOD: 18.0}), _verdict({MOD: 0.0, PROG: 6.6})
    assert judge.unread_trips(held, hissy) == [PROG]
    assert judge.prefer_over(held, {"cathar": hissy}) == "incumbent"
    assert not judge.provisional_trips(held, hissy)
    assert "unread on incumbent hiss_prog_excess_db" in gate_text.gate_reason(hissy, held)


def test_hiss_inside_its_tie_or_a_loose_gate_is_no_unread_trip(monkeypatch):
    held, hissy = _verdict({MOD: 18.0}), _verdict({MOD: 0.0, PROG: 6.6})
    assert not judge.unread_trips(held, _verdict({PROG: judge.RANKING[PROG][4]}))
    monkeypatch.setattr(config, "TWO_PASS_GATE_STRICT", False)
    assert not judge.unread_trips(held, hissy)


def test_a_reading_past_its_bound_takes_the_guards_jitter(monkeypatch):
    bound = judge.move_guards()[PUMP][2]
    past = bound + 20.0
    held = _verdict({PUMP: past})
    assert not judge.moved_worse(held, _verdict({PUMP: past + 0.5 * judge.BOUND_GUARD_JITTER}))
    assert judge.moved_worse(held, _verdict({PUMP: past + 2.0 * judge.BOUND_GUARD_JITTER})) == [PUMP]
    monkeypatch.setattr(config, "TWO_PASS_GATE_DEFECTS", False)
    assert judge.moved_worse(held, _verdict({PUMP: past + 0.5 * judge.BOUND_GUARD_JITTER})) == [PUMP]


# Defect damage.


def test_tape_007s_logged_residuals_are_damage():
    held = _residual("dropout", 3, 19.84)
    assert defect_damage.damages(held, _residual("dropout", 5, 43.05)) == ["dropout:3/19.84>5/43.05"]
    assert defect_damage.damages(held, _residual("dropout", 6, 125.50))


@pytest.mark.parametrize("events, excess", [(3, 43.05), (4, 22.0), (2, 43.05), (5, 10.0)])
def test_no_new_event_or_a_copys_scatter_is_not_damage(events, excess):
    assert not defect_damage.damages(_residual("dropout", 3, 19.84), _residual("dropout", events, excess))


@pytest.mark.parametrize("excess, choice", [(1.9, None), (2.5, "render")])
def test_a_copys_scatter_is_not_a_repair(excess, choice):
    assert defect_residual.choose(_residual("hum", 1, excess), {"render": _residual("hum", 0, 0.0)}) == choice


def test_no_residual_leaves_every_candidate():
    assert defect_damage.split({}, {"a": 1}, "incumbent") == ({"a": 1}, {})


def _gate_setup(tmp_path, monkeypatch, verdicts, residuals):
    incumbent = _incumbent(tmp_path)
    group = two_pass.Group((0,), [_scene(0, 20 * RATE)], pieces=[(0, 20 * RATE, 0)])
    group.renders = {name: _wav(tmp_path / f"{name}.wav", 0.5 * TONE[: 20 * RATE]) for name in verdicts if name != "incumbent"}
    source = _wav(tmp_path / "source.wav", TONE[: 20 * RATE])
    lines, tapes = [], []
    monkeypatch.setattr(judge, "judge", lambda _s, render, tape=None: tapes.append(tape) or verdicts[Path(render).stem])
    monkeypatch.setattr(defect_residual, "read_many", lambda *_a: residuals)
    monkeypatch.setattr(two_pass_incumbent, "log_msg", lines.append)
    return group, source, incumbent, lines, tapes


def test_a_damaged_best_gives_way_to_the_next_clean_one(tmp_path, monkeypatch):
    verdicts = {"incumbent": _verdict({PROG: 9.0}), "damaged": _verdict({PROG: 0.0}), "clean": _verdict({PROG: 2.0})}
    kept = _residual("dropout", 3, 19.84)
    residuals = {"incumbent": kept, "damaged": _residual("dropout", 5, 43.05), "clean": kept}
    group, source, incumbent, lines, tapes = _gate_setup(tmp_path, monkeypatch, verdicts, residuals)
    assert two_pass.gate(group, source, tmp_path, incumbent, RATE) == "clean"
    assert None not in tapes[:3]
    assert "damaged 0.00 damages dropout:3/19.84>5/43.05" in " ".join(lines)


def _own_context_gate(tmp_path, monkeypatch, held, own_moved):
    """The gate with `held` read on the tape's context and the version's own-file readings `own_moved` against a pump of 2."""
    on_tape = {"incumbent": _verdict(held), "version": _verdict({**held, PROG: 2.0})}
    own = {"incumbent": _verdict({PROG: 9.0, PUMP: 2.0}), "version": _verdict({PROG: 2.0, PUMP: own_moved})}
    group, source, incumbent, *_ = _gate_setup(tmp_path, monkeypatch, on_tape, {name: _residual("click", 0, 0.0) for name in on_tape})
    lines, read = [], []

    def judged(_source, render, tape=None):
        read.append(tape is None)
        return (own if tape is None else on_tape)[Path(render).stem]

    monkeypatch.setattr(judge, "judge", judged)
    monkeypatch.setattr(two_pass_gate_context, "log_msg", lines.append)
    return two_pass.gate(group, source, tmp_path, incumbent, RATE), lines, read


def test_a_guard_the_tapes_context_leaves_unread_refuses_on_the_groups_own(tmp_path, monkeypatch):
    choice, lines, _read = _own_context_gate(tmp_path, monkeypatch, {PROG: 9.0}, 8.0)
    assert choice == "incumbent"
    assert "refused version hiss_pump_db" in lines[0]


def test_a_version_clean_on_its_own_context_still_wins(tmp_path, monkeypatch):
    choice, lines, _read = _own_context_gate(tmp_path, monkeypatch, {PROG: 9.0}, 2.5)
    assert (choice, lines) == ("version", [])


def test_a_gate_with_every_guard_read_is_not_read_twice(tmp_path, monkeypatch):
    held = {**dict.fromkeys([*judge.GUARDS, *judge.move_guards()], 0.0), PROG: 9.0}
    choice, _lines, read = _own_context_gate(tmp_path, monkeypatch, held, 8.0)
    assert choice == "version"
    assert not any(read)


def test_a_version_the_tapes_context_refused_is_not_read_again(tmp_path):
    tape, held = {"incumbent": "side"}, _verdict({PROG: 9.0})
    refused = {"version": _verdict({PROG: 12.0})}
    assert two_pass_gate_context.own_passes(tmp_path, {}, {"incumbent": held, **refused}, refused, tape) == refused


def test_the_report_reads_a_damaged_entry_back():
    entry = gate_text.GATE_ENTRY.match("damaged 0.00 damages dropout:3/19.84>5/43.05")
    assert entry.group(3) == "damages"


def test_a_damaged_candidate_alone_keeps_the_incumbent(tmp_path, monkeypatch):
    verdicts = {"incumbent": _verdict({PROG: 9.0}), "damaged": _verdict({PROG: 0.0})}
    residuals = {"incumbent": _residual("click", 0, 0.0), "damaged": _residual("click", 1, 9.0)}
    group, source, incumbent, *_ = _gate_setup(tmp_path, monkeypatch, verdicts, residuals)
    assert two_pass.gate(group, source, tmp_path, incumbent, RATE) == "incumbent"


def test_the_defect_map_follows_the_groups_own_span(monkeypatch):
    group = two_pass.Group((0,), [_scene(10, 20), _scene(60, 100)], pieces=[(5, 25, 0), (55, 100, 20)])
    events = [{"type": "click", "start": start, "end": start + 1, "meta": {}} for start in (1, 7, 30)]
    group.gate_defect_map = {"version": 2, "sample_rate": RATE, "events": events}
    assert [event["start"] for event in two_pass_cluster.judged_map(group)["events"]] == [2, 15]
    monkeypatch.setattr(config, "TWO_PASS_JUDGE_OWN_SPAN", False)
    assert two_pass_cluster.judged_map(group) is group.gate_defect_map


# A cluster under the ear's window.


def test_a_lone_short_group_keeps_the_safe_version(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "judge", lambda *_a: pytest.fail("a short cluster was judged"))
    group = two_pass.Group((0,), [_scene(0, 14 * RATE)])
    assert two_pass_cluster.judge_cluster([group], [None], None, None, RATE) == "incumbent"
    pair = [group, two_pass.Group((0,), [_scene(20 * RATE, 22 * RATE)])]
    assert not two_pass_cluster._too_short(pair, RATE)


# The blended tape judged once.


def _regions(incumbent, tmp_path, margins):
    groups = []
    for number, margin in enumerate(margins, 1):
        start = (number - 1) * 5 * RATE
        group = two_pass.Group((number,), [_scene(start, start + 5 * RATE)], pieces=[(start, start + 5 * RATE, 0)])
        group.number, group.engine = number, "region_planned_apl"
        group.renders["region_planned_apl"] = _wav(tmp_path / f"r{number}.wav", 0.5 * TONE[: 5 * RATE])
        incumbent.margins[id(group)] = ({"region_planned_apl": margin}, tmp_path / f"span{number}.wav")
        groups.append(group)
    return groups


def _settle(monkeypatch, incumbent, groups, pumps):
    """`settle` with the blends reading `pumps` in turn against a whole incumbent at 0."""
    blends = []
    monkeypatch.setattr(two_pass_whole_gate, "stitch_groups", lambda chosen, *_a: blends.append([g.number for g in chosen]) or "blend.wav")
    monkeypatch.setattr(judge, "judge", lambda _s, render: _verdict({PUMP: pumps.pop(0) if render == "blend.wav" else 0.0}))
    two_pass_whole_gate.settle(groups, incumbent, RATE)
    return blends


def test_the_lowest_margin_region_goes_until_no_guard_trips(tmp_path, monkeypatch):
    incumbent = _incumbent(tmp_path)
    groups = _regions(incumbent, tmp_path, [5.0, 1.0, float("nan")])
    blends = _settle(monkeypatch, incumbent, groups, [9.0, 9.0, 0.0])
    assert blends == [[1, 2, 3], [1, 2], [1]]
    assert [group.engine for group in groups] == ["region_planned_apl", "incumbent", "incumbent"]
    assert groups[1].renders["incumbent"] == tmp_path / "span2.wav"


def test_a_blend_that_trips_nothing_is_read_once(tmp_path, monkeypatch):
    incumbent = _incumbent(tmp_path)
    groups = _regions(incumbent, tmp_path, [5.0, 1.0])
    assert _settle(monkeypatch, incumbent, groups, [0.0]) == [[1, 2]]
    assert all(group.engine == "region_planned_apl" for group in groups)


@pytest.mark.parametrize("key", ["TWO_PASS_REGION_SELECT", "TWO_PASS_GATE_STRICT"])
def test_the_blend_is_not_read_outside_the_planned_strict_gate(tmp_path, monkeypatch, key):
    monkeypatch.setattr(config, key, False)
    incumbent = _incumbent(tmp_path)
    assert not _settle(monkeypatch, incumbent, _regions(incumbent, tmp_path, [1.0]), [])


def test_the_blend_is_stitched_judged_and_removed(tmp_path, monkeypatch):
    incumbent = _incumbent(tmp_path)
    groups = _regions(incumbent, tmp_path, [5.0])
    seen = []

    def read(_source, render):
        seen.append(sf.info(str(render)).frames)
        return _verdict({PUMP: 0.0})

    monkeypatch.setattr(judge, "judge", read)
    two_pass_whole_gate.settle(groups, incumbent, RATE)
    assert seen == [40 * RATE, 40 * RATE]
    assert not list(tmp_path.glob("whole_blend*"))
