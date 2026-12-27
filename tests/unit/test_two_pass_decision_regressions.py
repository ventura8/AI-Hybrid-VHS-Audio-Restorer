"""Regression checks for early group preparation and whole-tape repair strategies."""

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from modules import config, defect_map, mains_vote, process_owner
from modules import two_pass as tp
from modules import two_pass_maps as maps
from modules import two_pass_switch as switch
from modules import verified_repair as verified


@pytest.fixture(name="schedule")
def _schedule(monkeypatch):
    incumbent = SimpleNamespace(path="clean", strategy={"sync_method": "shift"})
    monkeypatch.setattr(tp.two_pass_parallel, "enabled", lambda: True)
    monkeypatch.setattr(tp.two_pass_concurrency, "worker", nullcontext)
    monkeypatch.setattr(tp.two_pass_parallel, "tape_renders", lambda *_: incumbent)
    monkeypatch.setattr(tp, "_pass_two", lambda *args: args[-1])
    return lambda: tp._tape_and_groups(tp.APL, "tape", None, None, (tp.APL, {}, 1))


@pytest.mark.parametrize("error", [ValueError("bad group scan"), MemoryError()])
def test_early_failure(schedule, monkeypatch, error):
    monkeypatch.setattr(tp, "_early_groups", Mock(side_effect=error))
    if isinstance(error, MemoryError):
        with pytest.raises(MemoryError):
            schedule()
    else:
        assert schedule() == ("clean", "shift")


def _mapped(monkeypatch, kind, switches):
    document = {"version": defect_map.VERSION, "sample_rate": 48000, "events": [{"type": kind, "start": 100, "end": 200}]}
    monkeypatch.setattr(maps.sf, "info", lambda _: SimpleNamespace(frames=48000, samplerate=48000))
    monkeypatch.setattr(maps.event_repair, "read_map", lambda _: document)
    with maps.overriding(switches):
        return maps.with_tape_maps("two_pass", "tape", {})


def test_verified_click_does_not_activate_incumbent_repair(monkeypatch):
    monkeypatch.setattr(config, "TWO_PASS_VERIFIED_REPAIR", True)
    _mapped(monkeypatch, "click", {})
    strategy = tp._mapped_tape_strategy("two_pass", "tape", tp.APL, {})
    assert strategy == {}


def test_family_scan_and_cache(schedule, monkeypatch, tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"group")
    monkeypatch.setattr(mains_vote.filters, "SCANNER_MAINS_VOTE", "family")
    monkeypatch.setattr(mains_vote, "_tape_readings", lambda _: {50.0: 14, 60.0: 1})
    monkeypatch.setattr(mains_vote, "excess_by_family", lambda *_: {50.0: 1, 60.0: 14})
    monkeypatch.setattr(tp, "_SCAN_MEMO", {})
    monkeypatch.setattr(tp, "_scan", lambda *_: mains_vote.family_notch(None, 48000, 60))
    monkeypatch.setattr(tp, "_early_groups", lambda *_: tp._memo_scan(source, tp.APL))
    assert tp._memo_scan(source, tp.APL) == 60
    assert schedule() == 50
    assert tp._memo_scan(source, tp.APL) == 60


def test_verified_hum_survives_marking(monkeypatch):
    switches = config.TWO_PASS_PRESETS["planned_cathar"]["overrides"]
    strategy = _mapped(monkeypatch, "hum", switches)
    found = verified._map_of(verified._marked(strategy))
    assert found
    assert found["events"][0]["type"] == "hum"
    assert "defect_map" not in strategy


def test_quoted_false_keeps_repair_off(monkeypatch):
    assert _mapped(monkeypatch, "click", {"two_pass_whole_repair": "false"}) == {}


def test_tape_failure_joins_preparation(schedule, monkeypatch):
    started, finished = threading.Event(), threading.Event()

    def prepare(*_):
        started.set()
        threading.Event().wait(0.1)
        finished.set()
        raise ValueError("scan")

    def fail(*_):
        assert started.wait(3)
        raise ValueError("tape")

    monkeypatch.setattr(tp, "_early_groups", prepare)
    monkeypatch.setattr(tp.two_pass_parallel, "tape_renders", fail)
    with pytest.raises(ValueError, match="tape"):
        schedule()
    assert finished.is_set()


def test_early_owner(schedule, monkeypatch):
    monkeypatch.setattr(tp, "_early_groups", lambda *_: process_owner.current())
    with process_owner.owned_by("owner"):
        assert schedule() == "owner"


def test_apl_owner(monkeypatch):
    monkeypatch.setattr(switch, "_alternate_spec", lambda _: (tp.APL, {}))
    monkeypatch.setattr(tp, "_engine_available", lambda _: True)
    monkeypatch.setattr(switch, "_prep_apl", lambda *_: process_owner.current())
    with ThreadPoolExecutor(1) as pool, process_owner.owned_by("owner"):
        held = {"pool": pool}
        switch._submit_apl_prep(held, "apl")
        assert held["prep"][0].result() == "owner"


def test_explicit_repair_and_verified_maps_have_independent_kinds(monkeypatch):
    switches = {"two_pass_verified_repair": True, "two_pass_whole_repair": True}
    strategy = _mapped(monkeypatch, "click", switches)
    assert strategy["defect_map"]["events"] == strategy[verified.MAP_KEY]["events"]
    assert verified._marked(strategy)[verified.MAP_KEY] is strategy[verified.MAP_KEY]


def test_default_strategy_and_scan_fingerprint(monkeypatch):
    monkeypatch.setattr(maps.sf, "info", Mock(side_effect=AssertionError))
    strategy = {"sync_method": "shift"}
    assert maps.with_tape_maps("two_pass", "tape", strategy) is strategy
    assert maps.with_incumbent_maps("two_pass", "tape", strategy) is strategy
    assert mains_vote.family_stamp() == ()


def test_resume_keys_follow_family(monkeypatch):
    monkeypatch.setattr(tp.two_pass_stage_share, "active", lambda: True)
    monkeypatch.setattr(tp.two_pass_stage_share, "through_scan", lambda key, _: key)
    monkeypatch.setattr(tp, "file_sha256", lambda _: "same")
    monkeypatch.setattr(tp, "configured_model_stamps", lambda _: ())
    monkeypatch.setattr(tp, "config_digest", lambda: "config")
    group = tp.Group((), [])
    monkeypatch.setattr(mains_vote, "_TAPE_EXCESS", {})
    plain = tp._shared_scan("group", tp.APL)
    stamp = tp._group_stamp(group, 0, (), ())
    assert plain == tp.two_pass_stage_share.key_of("same", tp.APL, "config")
    mains_vote._TAPE_EXCESS.update({50.0: 14, 60.0: 1})
    assert tp._shared_scan("group", tp.APL) != plain
    assert tp._group_stamp(group, 0, (), ()) != stamp
