"""The incumbent gate's whole-file check (`two_pass_gate_whole_file_check`): a group refused only by a max_move trip
is stitched into the incumbent and the tripped guards are read again on the whole tape."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from modules import two_pass, two_pass_cluster, two_pass_whole_gate
from modules.ear import judge
from tests.unit.test_two_pass import RATE, _scene, _wav

PROG = "hiss_prog_excess_db.output.median"
PUMP = "hiss_pump_db.output.median"
PAUSE = "hiss_pause_excess_db.output.tail"


def _setup(tmp_path, monkeypatch, readings, on=True):
    """A one-group tape whose cathar render the group window refuses on PROG; `readings` maps file stems to verdicts."""
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_GATE_WHOLE_FILE_CHECK", on)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_JUDGE_OWN_SPAN", False)
    calls = []

    def fake(_source, render, _tape=None):
        calls.append(Path(render).stem)
        if Path(render).stem.startswith("whole_"):
            info = sf.info(str(render))
            calls.append((info.samplerate, info.frames))
        return readings[Path(render).stem]

    monkeypatch.setattr(judge, "judge", fake)
    tone = np.sin(np.arange(6 * RATE) / 5.0)
    original = _wav(tmp_path / "orig.wav", 0.1 * tone)
    incumbent = two_pass.Incumbent(_wav(tmp_path / "inc.wav", 0.4 * tone), {}, original=original)
    group = two_pass.Group((0,), [_scene(2 * RATE, 4 * RATE)], pieces=[(RATE, 5 * RATE, 0)], engine="cathar")
    group.renders["cathar"] = _wav(tmp_path / "cathar.wav", 0.2 * tone[: 4 * RATE])
    return group, incumbent, calls


def _group_readings(**whole):
    readings = {
        "incumbent": judge.Verdict({PROG: 1.0, PAUSE: 3.0}, [], 6.0, 1.2),
        "cathar": judge.Verdict({PROG: 1.6, PAUSE: 0.0}, [], 0.6, 1.2),
    }
    readings.update(whole)
    return readings


def _whole(moved):
    return _group_readings(inc=judge.Verdict({PROG: 1.0}, [], 5.0, 1.0), whole_cathar=judge.Verdict({PROG: moved}, [], 4.0, 1.0))


def _assert_stitched_and_removed(calls, tmp_path):
    """The whole-tape stitch was judged at full length, then deleted with its base."""
    assert (RATE, 6 * RATE) in calls
    assert not list(tmp_path.glob("whole_cathar*.wav"))


def test_a_group_window_trip_the_whole_file_does_not_show_ships_the_group(tmp_path, monkeypatch):
    group, incumbent, calls = _setup(tmp_path, monkeypatch, _whole(1.1))
    assert two_pass.gate(group, tmp_path / "s.wav", tmp_path, incumbent, RATE) == "cathar"
    assert group.engine == "cathar"
    assert group.gain == pytest.approx(2.0, rel=1e-3)
    assert calls.count("inc") == 1
    assert calls.count("whole_cathar") == 1
    _assert_stitched_and_removed(calls, tmp_path)


def test_a_trip_the_whole_file_also_shows_refuses_the_group(tmp_path, monkeypatch):
    group, incumbent, _calls = _setup(tmp_path, monkeypatch, _whole(1.6))
    assert two_pass.gate(group, tmp_path / "s.wav", tmp_path, incumbent, RATE) == "incumbent"
    assert group.engine == "incumbent"
    assert not list(tmp_path.glob("whole_cathar*.wav"))


def test_off_the_gate_reads_no_whole_file(tmp_path, monkeypatch):
    group, incumbent, calls = _setup(tmp_path, monkeypatch, _group_readings(), on=False)
    assert two_pass.gate(group, tmp_path / "s.wav", tmp_path, incumbent, RATE) == "incumbent"
    assert "inc" not in calls
    assert not (tmp_path / "whole_cathar.wav").exists()


def test_the_whole_incumbent_is_read_once_per_tape(tmp_path, monkeypatch):
    group, incumbent, calls = _setup(tmp_path, monkeypatch, _whole(1.1))
    two_pass_whole_gate.whole_incumbent(incumbent)
    two_pass.gate(group, tmp_path / "s.wav", tmp_path, incumbent, RATE)
    assert calls.count("inc") == 1


def test_an_incumbent_without_its_tape_is_not_rechecked(tmp_path, monkeypatch):
    group, incumbent, calls = _setup(tmp_path, monkeypatch, _group_readings())
    incumbent.original = None
    assert two_pass.gate(group, tmp_path / "s.wav", tmp_path, incumbent, RATE) == "incumbent"
    assert "inc" not in calls


def test_a_bound_trip_is_not_provisional():
    held = judge.Verdict({PUMP: 11.0, PAUSE: 3.0}, [], 6.0, 1.0)
    assert not judge.provisional_trips(held, judge.Verdict({PUMP: 15.5, PAUSE: 0.0}, [], 0.1, 1.0))
    assert judge.provisional_trips(held, judge.Verdict({PUMP: 14.5, PAUSE: 0.0}, [], 0.1, 1.0)) == [PUMP]


HELD = judge.Verdict({PROG: 1.0}, [], 6.0, 1.0)


@pytest.mark.parametrize(
    ("held", "candidate"),
    [
        (HELD, judge.Verdict({PROG: 1.6}, ["dnsmos"], 0.1, 1.0)),
        (HELD, judge.Verdict({PROG: float("nan")}, [], 0.1, 1.0)),
        (HELD, judge.Verdict({PROG: 1.6}, [], 9.0, 1.0)),
        (HELD, judge.Verdict({PROG: 1.1}, [], 0.1, 1.0)),
        (judge.Verdict(), judge.Verdict({PROG: 1.6}, [], 0.1, 1.0)),
    ],
    ids=["veto", "lost", "loses", "no-trip", "unread-incumbent"],
)
def test_only_a_winning_move_trip_is_provisional(held, candidate):
    assert not judge.provisional_trips(held, candidate)


def test_still_trips_reads_moves_bounds_and_lost_readings():
    held = judge.Verdict({PROG: 1.0, PUMP: 11.0})
    assert judge.still_trips(held, judge.Verdict({PROG: 1.3, PUMP: 15.5}), [PROG, PUMP]) == [PUMP]
    assert judge.still_trips(held, judge.Verdict({PUMP: 11.0}), [PROG]) == [PROG]


def test_gaps_cover_the_tape_outside_the_scenes():
    scenes = [_scene(30, 50), _scene(10, 20), _scene(45, 60)]
    assert two_pass_whole_gate.uncovered(scenes, 100) == [(0, 10), (20, 30), (60, 100)]
    assert not two_pass_whole_gate.uncovered([_scene(0, 100)], 100)


def test_the_provisional_stitch_keeps_the_final_partial_row(tmp_path, monkeypatch):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_HOP_MS", 100.0)
    total = 30 * RATE + RATE // 20
    original = _wav(tmp_path / "orig.wav", np.zeros(total))
    incumbent = two_pass.Incumbent(original, {}, original=original)
    group = two_pass.Group((0,), [_scene(0, 30 * RATE)], pieces=[(0, total, 0)], engine="cathar")
    group.renders["cathar"] = _wav(tmp_path / "cathar.wav", np.ones(total))
    checked = two_pass_whole_gate.stitch_groups([group], incumbent, RATE, tmp_path / "check.wav")
    delivered = two_pass.stitch([group], RATE, total, tmp_path / "final.wav", RATE)
    np.testing.assert_array_equal(sf.read(checked)[0], sf.read(delivered)[0])


@pytest.mark.parametrize("include_first", [False, True])
def test_whole_check_uses_first_delivery_groups_rate_even_when_judged_last(tmp_path, include_first):
    total = 4 * RATE
    original = _wav(tmp_path / "orig.wav", np.zeros(total))
    incumbent = two_pass.Incumbent(original, {}, original=original)
    first = two_pass.Group((0,), [_scene(0, 2 * RATE)], pieces=[(0, total, 0)], engine="incumbent", renders={"incumbent": original})
    later = two_pass.Group((1,), [_scene(2 * RATE, total)], pieces=[(0, total, 0)], engine="cathar")
    later.renders["cathar"] = _wav(tmp_path / "later.wav", np.ones(2 * total), 2 * RATE)
    if include_first:
        first.engine = "cathar"
        first.renders["cathar"] = _wav(tmp_path / "first.wav", np.full(total, 0.25))
    chosen = [later, first] if include_first else [later]
    checked = two_pass_whole_gate.stitch_groups(chosen, incumbent, RATE, tmp_path / "check.wav")
    delivered = two_pass.stitch([first, later], RATE, total, tmp_path / "final.wav", two_pass.two_pass_switch.pad_samples(RATE))
    assert sf.info(checked).samplerate == sf.info(delivered).samplerate
    np.testing.assert_array_equal(sf.read(checked)[0], sf.read(delivered)[0])


def test_a_group_covering_the_tape_stitches_alone(tmp_path):
    tone = np.sin(np.arange(2 * RATE) / 5.0)
    original = _wav(tmp_path / "orig.wav", tone)
    incumbent = two_pass.Incumbent(_wav(tmp_path / "inc.wav", tone), {}, original=original)
    group = two_pass.Group((0,), [_scene(0, 2 * RATE)], pieces=[(0, 2 * RATE, 0)], engine="cathar")
    group.renders["cathar"] = _wav(tmp_path / "cathar.wav", 0.5 * tone)
    path = two_pass_whole_gate.stitch_into(group, "cathar", incumbent.path, incumbent, RATE)
    data, _rate = sf.read(str(path))
    np.testing.assert_allclose(data, tone, atol=1e-3)


def test_values_name_each_guard_before_and_after():
    text = two_pass_whole_gate.guard_values([PROG], judge.Verdict({PROG: 1.0}), judge.Verdict())
    assert text == "hiss_prog_excess_db 1.00 -> n/a"


def test_cluster_step_down_skips_candidates_a_member_does_not_hold(tmp_path, monkeypatch):
    """A cluster member missing a mid-margin render steps down to the lower-margin winner it holds, not straight to incumbent."""
    span = _wav(tmp_path / "span.wav", np.ones(100))
    top = _wav(tmp_path / "top.wav", np.ones(100))
    low = _wav(tmp_path / "low.wav", np.ones(100))
    incumbent = two_pass.Incumbent(span, {}, engine="auto_pure_linear")
    member = two_pass.Group((0,), [_scene(0, 100)], pieces=[(0, 100, 0)], engine="top", number=2)
    member.renders = {"top": top, "low": low}
    held = judge.Verdict({PROG: 4.0}, [], 12.0, 1.2)
    verdicts = {
        "top": judge.Verdict({PROG: 0.2}, [], 0.6, 1.2),
        "mid": judge.Verdict({PROG: 1.0}, [], 3.0, 1.2),
        "low": judge.Verdict({PROG: 2.0}, [], 6.0, 1.2),
    }
    lines = []
    monkeypatch.setattr(two_pass_whole_gate, "log_msg", lines.append)
    two_pass_cluster._remember(incumbent, ([member], [span]), (held, verdicts), verdicts)
    two_pass_whole_gate._step_down(member, incumbent)
    assert member.engine == "low"
    assert "next-best version, low" in lines[-1]


def test_the_blend_the_check_passed_ships_only_for_the_same_regions(tmp_path):
    blend = _wav(tmp_path / "whole_blend.wav", np.ones(100))
    chosen = two_pass.Group((0,), [_scene(0, 100)], pieces=[(0, 100, 0)], engine="light", gain=1.5)
    kept = two_pass.Group((1,), [_scene(100, 200)], pieces=[(100, 200, 0)], engine="incumbent")
    incumbent = two_pass.Incumbent(blend, {}, engine="auto_pure_linear")
    assert two_pass_whole_gate.checked_blend([chosen, kept], incumbent) is None
    incumbent.checked = (two_pass_whole_gate._picks([chosen]), blend)
    assert two_pass_whole_gate.checked_blend([chosen, kept], incumbent) == blend
    assert two_pass._restored([chosen, kept], incumbent, blend, tmp_path, RATE) == blend
    chosen.gain = 1.0
    assert two_pass_whole_gate.checked_blend([chosen, kept], incumbent) is None


@pytest.mark.parametrize("tripped, stays", [([], True), ([PROG], False)])
def test_the_checked_blend_stays_on_disk_only_when_it_ships(tmp_path, monkeypatch, tripped, stays):
    out = tmp_path / "whole_blend.wav"
    incumbent = two_pass.Incumbent(tmp_path / "inc.wav", {}, engine="auto_pure_linear", original=tmp_path / "src.wav")
    incumbent.whole_verdict = judge.Verdict()
    chosen = two_pass.Group((0,), [_scene(0, 100)], pieces=[(0, 100, 0)], engine="light")
    chosen.blended.add("light")
    monkeypatch.setattr(two_pass_whole_gate, "stitch_groups", lambda *_a: _wav(out, np.ones(10)))
    monkeypatch.setattr(judge, "judge", lambda *_a: judge.Verdict())
    monkeypatch.setattr(judge, "guard_trips", lambda *_a: tripped)
    assert two_pass_whole_gate._blend_trips([chosen], incumbent, RATE) == tripped
    assert (out.is_file(), incumbent.checked is not None) == (stays, stays)
