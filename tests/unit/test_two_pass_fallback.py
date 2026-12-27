"""A recoverable error after the safe version is rendered keeps that version, for its groups or the whole tape."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from modules import processing, region_blend, two_pass, two_pass_fallback, two_pass_incumbent, two_pass_whole_gate
from modules.ear import judge
from tests.unit.test_two_pass import RATE
from tests.unit.two_pass_parallel_helpers import APL, CATHAR, tape

FELL_BACK = two_pass_fallback.FELL_BACK
REGION = f"region_{CATHAR}"
SCHEDULES = pytest.mark.parametrize("parallel", [True, False])


def _verdict(_source, render, _tape=None):
    """Every region candidate beats the incumbent."""
    value = 5.0 if Path(render).stem == "incumbent" else 0.1
    return judge.Verdict({"hiss_prog_excess_db.output.median": value}, [], value, 0.1)


@pytest.fixture(name="ship")
def _ship(tmp_path, monkeypatch):
    """`ship(parallel)` runs a two-group tape both of whose groups the region candidate wins; returns what shipped."""
    original = tape(tmp_path, monkeypatch)
    shipped, lines = {"root": tmp_path / "two_pass"}, []
    monkeypatch.setattr(judge, "judge", _verdict)
    # The fake tape's 4 s scenes are under the ear's 15 s, which the own-span gate refuses unheard.
    for name in ("GATE_STRICT", "GATE_DEFECTS", "JUDGE_OWN_SPAN"):
        monkeypatch.setattr(two_pass.cfg, f"TWO_PASS_{name}", False)
    monkeypatch.setattr(processing, "_align_stems", lambda _ref, src, dst, **kw: shipped.update(path=Path(src), sync=kw["sync_method"]))
    for module in (two_pass, two_pass_fallback):
        monkeypatch.setattr(module, "log_msg", lambda text, **_kw: lines.append(text))

    def ship(parallel):
        monkeypatch.setattr(two_pass.cfg, "TWO_PASS_PARALLEL", parallel)
        assert two_pass.run("auto", tmp_path, original, tmp_path / "v.mkv", tmp_path / "out.mkv", 8.0) is True
        shipped["fallbacks"] = [line for line in lines if line.endswith(f"{FELL_BACK}.")]
        shipped["lines"] = lines
        return shipped

    return ship


def _engines(shipped):
    return [group["engine"] for group in json.loads((shipped["root"] / "groups.json").read_text(encoding="utf-8"))]


def _failing(monkeypatch, module, name, error, when=lambda *_a: True):
    """`module.name` raises `error` when `when(*args)` holds, else runs as before."""
    real = getattr(module, name)

    def call(*args, **kwargs):
        if when(*args):
            raise error
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, call)


def _assert_whole_tape_kept(shipped):
    assert shipped["path"] == shipped["root"] / "incumbent" / f"{APL}.wav"
    assert shipped["sync"] == "shift"
    assert len(shipped["fallbacks"]) == 1
    assert "the whole tape" in shipped["fallbacks"][0]
    assert not [name for name in two_pass_fallback.DELIVERY_FILES if (shipped["root"] / name).exists()]


@SCHEDULES
def test_without_an_error_both_groups_take_the_region(ship, parallel):
    shipped = ship(parallel)
    assert shipped["path"].name == "blended.wav"
    assert shipped["fallbacks"] == []
    assert _engines(shipped) == [REGION, REGION]


@SCHEDULES
def test_a_failed_group_gate_keeps_the_incumbent_for_that_group_only(ship, monkeypatch, parallel):
    _failing(monkeypatch, two_pass, "gate", ValueError("bad reading"), lambda group, *_a: group.number == 1)
    shipped = ship(parallel)
    assert _engines(shipped) == ["incumbent", REGION]
    assert shipped["path"].name == "blended.wav"
    assert len(shipped["fallbacks"]) == 1
    assert "ValueError: bad reading); G1 " in shipped["fallbacks"][0]


def test_a_failed_group_gate_beside_the_whole_file_check_keeps_the_incumbent(ship, monkeypatch):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_GATE_WHOLE_FILE_CHECK", True)
    _failing(monkeypatch, two_pass, "gate", ValueError("bad reading"), lambda group, *_a: group.number == 2)
    assert _engines(ship(True)) == [REGION, "incumbent"]


@SCHEDULES
def test_a_failed_cluster_gate_keeps_the_incumbent_for_that_cluster_only(ship, monkeypatch, parallel):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_CLUSTER_GATE", True)
    _failing(monkeypatch, two_pass_incumbent, "_gate_cluster", OSError("no span"), lambda members, *_a: members[0].number == 1)
    shipped = ship(parallel)
    assert _engines(shipped) == ["incumbent", REGION]
    assert len(shipped["fallbacks"]) == 1
    assert "G1 " in shipped["fallbacks"][0]


@SCHEDULES
def test_a_failure_outside_one_cluster_keeps_the_waiting_groups(ship, monkeypatch, parallel):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_CLUSTER_GATE", True)
    _failing(monkeypatch, two_pass_incumbent.two_pass_cluster, "clusters", ValueError("no clusters"))
    shipped = ship(parallel)
    assert _engines(shipped) == ["incumbent", "incumbent"]
    assert shipped["path"].parent.name == "incumbent"


@SCHEDULES
@pytest.mark.parametrize("error", [ValueError("odd shapes"), OSError("disk full")])
def test_a_failed_blend_ships_the_incumbent_and_leaves_no_partial(ship, monkeypatch, parallel, error):
    monkeypatch.setattr(region_blend, "CHUNK", region_blend.HOP * 4)
    _failing(monkeypatch, region_blend, "_chunk", error, lambda _plan, start, _stop: start > 0)
    _assert_whole_tape_kept(ship(parallel))


@SCHEDULES
def test_a_failed_stitch_ships_the_incumbent_and_leaves_no_partial(ship, monkeypatch, parallel):
    monkeypatch.setattr(two_pass.two_pass_switch, "is_blended", lambda _group: False)
    _failing(monkeypatch, two_pass, "_blend", ValueError("odd shapes"))
    _assert_whole_tape_kept(ship(parallel))


@SCHEDULES
def test_a_failed_group_step_ships_the_incumbent(ship, monkeypatch, parallel):
    _failing(monkeypatch, two_pass, "_decide_group", ValueError("bad cut"))
    _assert_whole_tape_kept(ship(parallel))


@SCHEDULES
@pytest.mark.parametrize("name", ["gate", "_restored", "_decide_group", "_gate_short"])
def test_out_of_memory_still_fails_the_file(ship, monkeypatch, parallel, name):
    _failing(monkeypatch, two_pass, name, MemoryError())
    with pytest.raises(MemoryError):
        ship(parallel)


def test_a_failed_group_leaves_the_held_picks_and_is_cut_again(tmp_path, monkeypatch):
    group = two_pass.Group((0,), [], source=tmp_path / "g" / "source.wav", failed=True, pending=True)
    other = two_pass.Group((1,), [])
    incumbent = two_pass.Incumbent(tmp_path / "i.wav", {"sync_method": "shift"})
    incumbent.deferred = [(1.0, 1, group, REGION, None), (2.0, 2, other, REGION, None)]
    monkeypatch.setattr(two_pass, "cut_incumbent", lambda _wav, _group, path, _rate: path)
    two_pass_fallback.keep_failed([group, other], incumbent, RATE)
    assert [held[2] for held in incumbent.deferred] == [other]
    assert group.renders == {"incumbent": tmp_path / "g" / "incumbent.wav"}
    assert group.engine == "incumbent"
    assert not group.failed
    assert not group.pending


def test_a_delivery_file_that_stays_is_logged(tmp_path, monkeypatch):
    lines = []
    (tmp_path / "blended.wav").mkdir()
    monkeypatch.setattr(two_pass_fallback, "log_msg", lambda text, **_kw: lines.append(text))
    incumbent = SimpleNamespace(path="clean", strategy={})
    assert two_pass_fallback.whole_tape("pass 2", ValueError("x"), incumbent, tmp_path) == ("clean", None)
    assert len(lines) == 2
    assert "could not remove blended.wav" in lines[1]


@pytest.fixture(name="old_keys")
def _old_keys(monkeypatch):
    """The old configuration's group-render keys on, with any group long enough for the ear pick; the sources rendered."""
    rendered, render = [], two_pass.render
    monkeypatch.setattr(two_pass, "render", lambda source, *a, **kw: rendered.append(Path(source).name) or render(source, *a, **kw))
    for key in ("TWO_PASS_ENGINE_CANDIDATE", "TWO_PASS_ENGINE_EAR_PICK", "TWO_PASS_CONCURRENT_CATHAR"):
        monkeypatch.setattr(two_pass.cfg, key, True)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_EAR_PICK_MIN_S", 0.0)
    return rendered


@SCHEDULES
@pytest.mark.parametrize("mode", ["auto", APL, CATHAR])
@pytest.mark.parametrize("engine", [APL, CATHAR])
def test_old_group_keys_render_no_group_under_region_selection(ship, old_keys, monkeypatch, parallel, mode, engine):
    run = two_pass.run
    monkeypatch.setattr(two_pass, "rule_engine", lambda *_a: engine)
    monkeypatch.setattr(two_pass, "run", lambda _mode, *args: run(mode, *args))
    notes = [line for line in ship(parallel)["lines"] if "No effect with two_pass_region_select" in line]
    assert set(old_keys) == {"o.wav"}
    assert len(notes) == 1
    assert "two_pass_engine_candidate, two_pass_engine_ear_pick" in notes[0]


@pytest.mark.parametrize("region, keys, noted", [(True, False, False), (False, True, False), (True, True, True)])
def test_the_ignored_keys_are_named_only_when_they_are_on_and_ignored(monkeypatch, region, keys, noted):
    lines = []
    monkeypatch.setattr(two_pass, "log_msg", lines.append)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_REGION_SELECT", region)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_ENGINE_CANDIDATE", keys)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_ENGINE_EAR_PICK", keys)
    two_pass._log_ignored_keys()
    assert bool(lines) is noted


@SCHEDULES
def test_an_unreadable_map_in_the_same_as_incumbent_check_leaves_only_that_candidate_out(ship, monkeypatch, parallel):
    """The check runs once the incumbent is rendered, so its error costs the candidate, never the file."""
    switch = two_pass.two_pass_switch
    _failing(monkeypatch, switch, "same_as_incumbent", ValueError("bad map"), lambda engine, *_a: engine == APL)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_REGION_CANDIDATES", ["planned_apl", CATHAR])
    lines = []
    monkeypatch.setattr(switch, "log_msg", lambda text, **_kw: lines.append(text))
    shipped = ship(parallel)
    assert _engines(shipped) == [REGION, REGION]
    assert len([line for line in lines if "region candidate planned_apl failed (bad map); left out" in line]) == 1


@SCHEDULES
@pytest.mark.parametrize("nested", [True, False])
def test_an_error_inside_the_ear_reaches_only_its_group(ship, monkeypatch, parallel, nested):
    """The error starts in one candidate's judge, on the group pool's thread or the nested candidate pool's."""

    def broken(source, render, _tape=None):
        if "group_00" in str(render) and Path(render).stem != "incumbent":
            raise ValueError("odd window")
        return _verdict(source, render)

    monkeypatch.setattr(judge, "judge", broken)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_GATE_WHOLE_FILE_CHECK", nested)
    shipped = ship(parallel)
    assert _engines(shipped) == ["incumbent", REGION]
    assert len(shipped["fallbacks"]) == 1


def test_a_failed_preparation_leaves_no_delivery_file_of_an_earlier_run(ship, monkeypatch):
    root = ship(True)["root"]
    assert (root / "groups.json").exists()
    assert (root / "blended.wav").exists()
    _failing(monkeypatch, two_pass, "_early_groups", ValueError("bad cut"))
    _assert_whole_tape_kept(ship(True))


@SCHEDULES
def test_a_failed_whole_tape_check_ships_no_unchecked_version(ship, monkeypatch, parallel):
    """The check stands between the region picks and the output: when it cannot run, none of them ships."""
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_GATE_STRICT", True)
    _failing(monkeypatch, two_pass_whole_gate, "_blend_trips", ValueError("unreadable blend"))
    shipped = ship(parallel)
    assert _engines(shipped) == ["incumbent", "incumbent"]
    assert len(shipped["fallbacks"]) == 1
    assert "the whole-tape check failed" in shipped["fallbacks"][0]


def test_out_of_memory_in_the_whole_tape_check_fails_the_file(ship, monkeypatch):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_GATE_STRICT", True)
    _failing(monkeypatch, two_pass_whole_gate, "_blend_trips", MemoryError("blend"))
    with pytest.raises(MemoryError):
        ship(False)
