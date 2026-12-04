"""`two_pass_repair_audible_only`: the event repair leaves a click its meta reads inaudible alone."""

import numpy as np

from modules import cathar_repair_apl
from modules import config as cfg
from modules import event_repair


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
    monkeypatch.setattr(cfg, "TWO_PASS_REPAIR_AUDIBLE_ONLY", False)
    events = [_click(10, audible=False), _click(100, audible=True), _click(200)]
    assert cathar_repair_apl.events_of(_map(events), ("click",)) == events


def test_cathar_repair_for_apl_skips_inaudible_clicks_on(monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_REPAIR_AUDIBLE_ONLY", True)
    events = [_click(10, audible=False), _click(100, audible=True), _click(200)]
    assert cathar_repair_apl.events_of(_map(events), ("click",)) == events[1:]
