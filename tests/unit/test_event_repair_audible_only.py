"""`two_pass_repair_audible_only`: the event repair leaves a click its meta reads inaudible alone."""

import numpy as np

import modules.config as cfg
from modules import cathar_repair_apl, cathar_spans, event_repair


def _click(start, audible=None):
    meta = {"peak": start + 1}
    if audible is not None:
        meta["audible"] = audible
    return {"type": "click", "start": start, "end": start + 3, "channel": 0, "severity": 20.0, "meta": meta}


def _map(events):
    return {"version": event_repair.MAP_VERSION, "sample_rate": 48000, "events": events}


def test_off_repairs_every_click(monkeypatch):
    """Off, every click is repaired, inaudible or not."""
    monkeypatch.setattr(cfg, "TWO_PASS_REPAIR_AUDIBLE_ONLY", False)
    events = [_click(1000, False), _click(2000, True), _click(3000)]
    assert event_repair.repair_events(_map(events)) == events


def test_on_skips_only_inaudible_clicks(monkeypatch):
    """On, only a click flagged inaudible is left out."""
    monkeypatch.setattr(cfg, "TWO_PASS_REPAIR_AUDIBLE_ONLY", True)
    events = [_click(1000, False), _click(2000, True), _click(3000)]
    assert event_repair.repair_events(_map(events)) == events[1:]


def test_on_keeps_other_kinds_and_metaless_events(monkeypatch):
    """On, other kinds and clicks without a meta dict are kept."""
    monkeypatch.setattr(cfg, "TWO_PASS_REPAIR_AUDIBLE_ONLY", True)
    crackle = {"type": "crackle", "start": 0, "end": 100, "channel": 0, "severity": 5.0, "meta": {"audible": False}}
    bare = {"type": "click", "start": 10, "end": 12, "channel": 0, "severity": 20.0, "meta": None}
    assert not event_repair.skipped_inaudible(crackle)
    assert not event_repair.skipped_inaudible(bare)


def test_on_leaves_inaudible_click_samples_unchanged(monkeypatch):
    """On, an inaudible click's samples keep their values; off, they are repaired."""
    monkeypatch.setattr(cfg, "TWO_PASS_REPAIR_AUDIBLE_ONLY", True)
    rng = np.random.default_rng(0)
    audio = (0.01 * rng.standard_normal((48000, 1))).astype(np.float32)
    audio[20000:20003, 0] = 0.9
    out, count = event_repair.repair_array(audio, 48000, _map([_click(20000, False)]))
    np.testing.assert_array_equal(out, audio)
    assert count == 0
    monkeypatch.setattr(cfg, "TWO_PASS_REPAIR_AUDIBLE_ONLY", False)
    repaired, count = event_repair.repair_array(audio, 48000, _map([_click(20000, False)]))
    assert count == 1
    assert np.abs(repaired[20000:20003, 0]).max() < 0.9


def test_cathar_repair_for_apl_keeps_inaudible_clicks_off(monkeypatch):
    """Off, the cathar repair for APL takes every click, inaudible or not."""
    monkeypatch.setattr(cfg, "TWO_PASS_REPAIR_AUDIBLE_ONLY", False)
    events = [_click(10, audible=False), _click(100, audible=True), _click(200)]
    assert cathar_repair_apl.events_of(_map(events), ("click",)) == events


def test_cathar_repair_for_apl_skips_inaudible_clicks_on(monkeypatch):
    """On, the cathar repair for APL leaves the clicks read inaudible."""
    monkeypatch.setattr(cfg, "TWO_PASS_REPAIR_AUDIBLE_ONLY", True)
    events = [_click(10, audible=False), _click(100, audible=True), _click(200)]
    assert cathar_repair_apl.events_of(_map(events), ("click",)) == events[1:]


def _crackle(start):
    return {"type": "crackle", "start": start, "end": start + 50, "channel": 0, "severity": 5.0, "meta": {}}


def _strategy(events):
    return {"defect_map": _map(events)}


def test_events_for_drops_inaudible_clicks_on(monkeypatch):
    """On, cathar's event-confined declick and decrackle leave an inaudible click out (bug 1)."""
    monkeypatch.setattr(cfg, "TWO_PASS_REPAIR_AUDIBLE_ONLY", True)
    events = [_click(1000, False), _click(2000, True), _crackle(5000)]
    with cathar_spans.active(_map(events)):
        assert cathar_spans.events_for("declick") == events[1:]
        assert cathar_spans.events_for("decrackle") == events[1:]


def test_events_for_keeps_every_click_off(monkeypatch):
    """Off, the stages see every click as before."""
    monkeypatch.setattr(cfg, "TWO_PASS_REPAIR_AUDIBLE_ONLY", False)
    events = [_click(1000, False), _click(2000, True), _crackle(5000)]
    with cathar_spans.active(_map(events)):
        assert cathar_spans.events_for("declick") == events
        assert cathar_spans.mode("declick") == cathar_spans.EVENTS


def test_all_inaudible_map_skips_not_widens(monkeypatch):
    """On, a map of inaudible clicks only stays active and the click stages skip, never run whole-file (bug 2)."""
    monkeypatch.setattr(cfg, "TWO_PASS_REPAIR_AUDIBLE_ONLY", True)
    strategy = _strategy([_click(1000, False), _click(2000, False)])
    defect_map = event_repair.active_map(strategy)
    assert defect_map is not None
    with cathar_spans.active(defect_map):
        assert cathar_spans.mode("declick") == cathar_spans.SKIP
        assert cathar_spans.mode("decrackle") == cathar_spans.SKIP
    assert not event_repair.has_spans(strategy["defect_map"])


def test_active_map_and_has_spans_unchanged_off(monkeypatch):
    """Off, the same map is active and counts its spans as before."""
    monkeypatch.setattr(cfg, "TWO_PASS_REPAIR_AUDIBLE_ONLY", False)
    strategy = _strategy([_click(1000, False)])
    assert event_repair.active_map(strategy) is not None
    assert event_repair.has_spans(strategy["defect_map"])
    with cathar_spans.active(event_repair.active_map(strategy)):
        assert cathar_spans.mode("declick") == cathar_spans.EVENTS


def test_active_map_none_without_repair_kinds(monkeypatch):
    """A map with no event of a repair kind (or none at all) is still no map, either way the key is set."""
    for flag in (False, True):
        monkeypatch.setattr(cfg, "TWO_PASS_REPAIR_AUDIBLE_ONLY", flag)
        buzz = {"type": "buzz", "start": 0, "end": 100, "channel": 0, "severity": 1.0, "meta": {}}
        assert event_repair.active_map(_strategy([buzz])) is None
        assert event_repair.active_map(_strategy([])) is None
        assert event_repair.active_map(None) is None
