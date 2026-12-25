"""Two-pass events (`two_pass_repair_events`): pass 1's events mapped into each group file and handed to the render."""

import numpy as np
import pytest
import soundfile as sf

from modules import two_pass, wow_warp
from modules.vhs_segments import Scene

RATE = 8000


def _scene(start, stop):
    return Scene(start, stop, "recording", 0, "speech", {}, {"crackle": False, "clipped": False, "dropouts": 0})


def _wav(path, data):
    sf.write(str(path), np.asarray(data, dtype=np.float32), RATE, subtype="FLOAT")
    return path


def test_group_events_map_into_the_group_file_in_seconds():
    """An event lands at its offset in each padded piece it overlaps, clipped to the piece; others are dropped."""
    group = two_pass.Group(("k",), [], pieces=[(0, 2 * RATE, 0), (5 * RATE, 7 * RATE, 2 * RATE)])
    events = [
        {"kind": "clicks", "start": RATE, "stop": RATE + RATE // 2},
        {"kind": "dropout", "start": 6 * RATE, "stop": 8 * RATE},
        {"kind": "clicks", "start": 3 * RATE, "stop": 4 * RATE},
    ]
    assert two_pass.group_events(events, group, RATE) == [
        {"kind": "clicks", "start_s": 1.0, "stop_s": 1.5},
        {"kind": "dropout", "start_s": 3.0, "stop_s": 4.0},
    ]


def test_legacy_repair_events_follow_wow_before_piece_clipping(tmp_path, monkeypatch):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_WOW_CORRECT", True)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_REPAIR_EVENTS", True)
    original = _wav(tmp_path / "o.wav", np.zeros(2 * RATE))
    knots = (0, 2 * RATE, [0, RATE, 2 * RATE], [0, RATE + 160, 2 * RATE])
    wow_warp.save_warp(tmp_path / wow_warp.WARP_NAME, [knots], RATE)
    group = two_pass.Group(("k",), [_scene(RATE + 100, 2 * RATE)])
    events = [{"kind": "clicks", "start": RATE, "stop": RATE + 80}]
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_PAD_S", 0.0)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_CONCURRENT_CATHAR", False)
    monkeypatch.setattr(two_pass, "_decide", lambda *_a: True)
    two_pass._render_groups(two_pass.APL, [group], original, tmp_path, RATE, events)
    assert group.events == [{"kind": "clicks", "start_s": 60 / RATE, "stop_s": 139 / RATE}]
    assert events[0]["start"] == RATE


def test_scanned_carries_the_group_events_only_when_there_are_some(monkeypatch):
    monkeypatch.setattr(two_pass, "_scan", lambda _s, engine: {"mode": engine})
    group = two_pass.Group(("k",), [])
    assert "repair_events" not in two_pass._scanned(group, "s.wav", "cathar")
    group.events = [{"kind": "clicks", "start_s": 0.0, "stop_s": 0.1}]
    assert two_pass._scanned(group, "s.wav", "cathar")["repair_events"] == group.events


@pytest.mark.parametrize("enabled", [False, True])
def test_render_groups_hands_events_only_behind_the_switch(tmp_path, monkeypatch, enabled):
    original = _wav(tmp_path / "o.wav", np.zeros(4 * RATE))
    group = two_pass.Group(("k",), [_scene(0, 2 * RATE)])
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_REPAIR_EVENTS", enabled)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_PAD_S", 0.5)
    monkeypatch.setattr(two_pass, "_decide", lambda *_a: True)
    events = [{"kind": "clicks", "start": RATE, "stop": RATE + 80}]
    assert two_pass._render_groups("auto_pure_linear", [group], original, tmp_path, RATE, events) is True
    assert group.events == ([{"kind": "clicks", "start_s": 1.0, "stop_s": 1.01}] if enabled else [])
