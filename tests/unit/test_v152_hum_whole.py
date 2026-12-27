"""`two_pass_hum_subtract` on the incumbent (the single pass inside two-pass): its whole-tape map carries the tape's hum
spans, warped like the group maps; with the key off the map, strategy and stamp keep their bytes. A one-scene tape
writes the raw tape's timeline only when its single pass reads the raw tape."""

from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from modules import config as cfg
from modules import defect_map, two_pass, two_pass_maps, wow_warp
from modules.two_pass_incumbent import render_incumbent
from scripts import confirm_presets_inputs

RATE = 48000
STRATEGY = {"mode": "auto_pure_linear", "sync_method": "shift"}
CLICK = {"type": "click", "start": 30000, "end": 30004, "channel": None, "severity": 0.5, "meta": {}}
HUM = {"type": "hum", "start": 48000, "end": 72000, "channel": None, "severity": 0.5, "meta": {}}


def _tape(tmp_path, events):
    """A 2 s stereo tape whose work folder holds a defect map of `events`; returns `(source, two-pass folder)`."""
    t = np.arange(2 * RATE) / RATE
    mono = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    source = tmp_path / "tape.wav"
    sf.write(str(source), np.column_stack([mono, mono]), RATE, subtype="FLOAT")
    defect_map.write({"version": defect_map.VERSION, "sample_rate": RATE, "source_sha": "0" * 64, "events": list(events)}, tmp_path)
    return source, tmp_path / "two_pass"


def _rendered(monkeypatch, source, folder):
    """`(strategy the incumbent rendered with, its folder's fingerprint)`."""
    seen = []
    monkeypatch.setattr(two_pass, "render", lambda _s, f, _e, strategy, _d=None: seen.append(strategy) or Path(f) / "out.wav")
    render_incumbent(source, folder, two_pass.APL, dict(STRATEGY))
    return seen[0], (folder / "incumbent" / "fingerprint.txt").read_text(encoding="utf-8")


def _spans(strategy):
    """`(type, start, end)` of each event in the strategy's defect map."""
    return [(event["type"], event["start"], event["end"]) for event in strategy["defect_map"]["events"]]


def test_hum_off_the_incumbent_keeps_its_strategy_and_stamp(tmp_path, monkeypatch):
    source, folder = _tape(tmp_path, [CLICK, HUM])
    monkeypatch.setattr(cfg, "TWO_PASS_WHOLE_REPAIR", True)
    strategy, stamp = _rendered(monkeypatch, source, folder)
    assert _spans(strategy) == [("click", 30000, 30004)]
    assert two_pass_maps.whole_kinds() == tuple(two_pass_maps.event_repair.REPAIR_KINDS)
    monkeypatch.setattr(cfg, "TWO_PASS_WHOLE_REPAIR", False)
    assert _rendered(monkeypatch, source, folder)[0] == STRATEGY
    assert not two_pass_maps.whole_kinds()
    assert stamp != _rendered(monkeypatch, source, folder)[1]


def test_hum_on_alone_carries_only_the_hum_spans(tmp_path, monkeypatch):
    source, folder = _tape(tmp_path, [CLICK, HUM])
    monkeypatch.setattr(cfg, "TWO_PASS_HUM_SUBTRACT", True)
    strategy, _stamp = _rendered(monkeypatch, source, folder)
    assert _spans(strategy) == [("hum", 48000, 72000)]


def test_hum_on_with_whole_repair_carries_both(tmp_path, monkeypatch):
    source, folder = _tape(tmp_path, [CLICK, HUM])
    monkeypatch.setattr(cfg, "TWO_PASS_HUM_SUBTRACT", True)
    monkeypatch.setattr(cfg, "TWO_PASS_WHOLE_REPAIR", True)
    assert _spans(_rendered(monkeypatch, source, folder)[0]) == [("click", 30000, 30004), ("hum", 48000, 72000)]


def test_hum_on_without_a_hum_span_keeps_the_strategy(tmp_path, monkeypatch):
    source, folder = _tape(tmp_path, [CLICK])
    monkeypatch.setattr(cfg, "TWO_PASS_HUM_SUBTRACT", True)
    assert _rendered(monkeypatch, source, folder)[0] == STRATEGY


def test_the_hum_spans_follow_the_wow_warp(tmp_path, monkeypatch):
    source, folder = _tape(tmp_path, [HUM])
    monkeypatch.setattr(cfg, "TWO_PASS_HUM_SUBTRACT", True)
    monkeypatch.setattr(cfg, "TWO_PASS_WOW_CORRECT", True)
    shifted = {**HUM, "start": 48100, "end": 72100}
    with (
        mock.patch.object(wow_warp, "load_warp", return_value="warp"),
        mock.patch.object(
            wow_warp, "warp_map", side_effect=lambda found, warp: {**found, "events": [shifted]} if warp == "warp" else found
        ),
    ):
        found = two_pass_maps.whole_defect_map(folder, source)
    assert [(event["start"], event["end"]) for event in found["events"]] == [(48100, 72100)]


def test_a_one_scene_tape_writes_the_raw_timeline_only_without_a_corrected_render(tmp_path):
    with mock.patch.object(two_pass, "write_single_pass_timeline") as written:
        with mock.patch.object(two_pass, "_one_scene_wow", return_value=True):
            assert two_pass.one_scene("auto", tmp_path, tmp_path / "a.wav", None, ()) is True
        written.assert_not_called()
        with mock.patch.object(two_pass, "_one_scene_wow", return_value=False):
            assert two_pass.one_scene("auto", tmp_path, tmp_path / "a.wav", None, ()) is False
        written.assert_called_once_with(tmp_path, tmp_path / "a.wav")


def test_hum_subtract_is_not_a_single_pass_key():
    """Off two-pass the single pass carries no defect map, so the key moves a one-scene tape only through the wow
    correction's incumbent render, and `two_pass_wow_correct` is already listed."""
    assert "two_pass_hum_subtract" not in confirm_presets_inputs.SINGLE_PASS_KEYS
    assert "two_pass_wow_correct" in confirm_presets_inputs.SINGLE_PASS_KEYS


def _whole_repair_reach(monkeypatch, source, folder, hum_on):
    """The map the incumbent's repair stages act on (`event_repair.active_map`) and the events they repair."""
    monkeypatch.setattr(cfg, "TWO_PASS_HUM_SUBTRACT", hum_on)
    active = two_pass_maps.event_repair.active_map(_rendered(monkeypatch, source, folder)[0])
    return active, two_pass_maps.event_repair.repair_events(active)


def test_inaudible_clicks_and_hum_leave_the_whole_file_repair_as_without_hum(tmp_path, monkeypatch):
    """A tape with hum and only skipped (inaudible) clicks: the hum key keeps only the hum in the map, so the repair
    stages see no active map and repair the whole file, exactly as with the key off."""
    quiet = {**CLICK, "meta": {"audible": False}}
    source, folder = _tape(tmp_path, [quiet, HUM])
    monkeypatch.setattr(cfg, "TWO_PASS_WHOLE_REPAIR", True)
    monkeypatch.setattr(cfg, "TWO_PASS_REPAIR_AUDIBLE_ONLY", True)
    assert _whole_repair_reach(monkeypatch, source, folder, False) == (None, [])
    assert _whole_repair_reach(monkeypatch, source, folder, True) == (None, [])
    assert _spans(_rendered(monkeypatch, source, folder)[0]) == [("hum", 48000, 72000)]


def test_audible_clicks_and_hum_repair_the_same_events_either_way(tmp_path, monkeypatch):
    """With a click left to repair, the hum key leaves the events the repair stages act on unchanged."""
    source, folder = _tape(tmp_path, [CLICK, HUM])
    monkeypatch.setattr(cfg, "TWO_PASS_WHOLE_REPAIR", True)
    off, on = (_whole_repair_reach(monkeypatch, source, folder, hum)[1] for hum in (False, True))
    assert off == on == [CLICK]
