"""Where the defect map reaches the render: each two-pass group's strategy, and the post-neural print source."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

import modules.processing as processing
from modules import defect_span_apply, event_repair, post_neural_suppress, two_pass, two_pass_maps
from modules.modes.cathar import CatharMode
from modules.vhs_segments import Scene

RATE = 8000


def _scene(start, stop):
    return Scene(start, stop, "recording", 0, "speech", {}, {"crackle": False, "clipped": False, "dropouts": 0})


def _map(*spans):
    events = [{"type": "dropout", "start": lo, "end": hi, "channel": None, "severity": 0.5, "meta": {}} for lo, hi in spans]
    return {"version": 1, "sample_rate": RATE, "source_sha": "0" * 64, "events": events}


def _original(tmp_path):
    path = tmp_path / "o.wav"
    sf.write(str(path), np.zeros(10 * RATE, dtype=np.float32), RATE, subtype="FLOAT")
    return path


@pytest.mark.parametrize("enabled", [False, True])
def test_a_group_takes_the_tape_map_in_its_own_timeline_behind_the_switch(tmp_path, monkeypatch, enabled):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_DEFECT_REPAIR", enabled)
    folder = tmp_path / "two_pass"
    (tmp_path / event_repair.DEFECT_MAP_NAME).write_text(json.dumps(_map((5 * RATE, 5 * RATE + 80))), encoding="utf-8")
    group = two_pass.Group(("k",), [_scene(0, RATE), _scene(5 * RATE, 6 * RATE)])
    mapped = two_pass_maps.group_defect_map(folder, _original(tmp_path), group, (RATE, RATE // 2))
    if not enabled:
        assert mapped is None
        return
    # The first piece runs 0-1.5 s, the second starts at 4.5 s: the event lands 0.5 s into it.
    assert [(e["start"], e["end"]) for e in mapped["events"]] == [(int(1.5 * RATE) + RATE // 2, int(1.5 * RATE) + RATE // 2 + 80)]


def test_a_group_without_a_tape_map_takes_none(tmp_path, monkeypatch):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_DEFECT_REPAIR", True)
    group = two_pass.Group(("k",), [_scene(0, RATE)])
    assert two_pass_maps.group_defect_map(tmp_path / "two_pass", _original(tmp_path), group, (RATE, 0)) is None


def test_scanned_carries_the_group_map_and_the_stamp_follows_it(monkeypatch):
    monkeypatch.setattr(two_pass, "_scan", lambda _s, engine: {"mode": engine})
    group = two_pass.Group(("k",), [_scene(0, RATE)])
    plain = two_pass._group_stamp(group, 0, ("m",), [])
    assert "defect_map" not in two_pass._scanned(group, "s.wav", "cathar")
    group.defect_map = _map((10, 20))
    assert two_pass._scanned(group, "s.wav", "cathar")["defect_map"] == group.defect_map
    assert two_pass._group_stamp(group, 0, ("m",), []) != plain


def test_post_neural_stages_hand_the_strategy_to_the_suppressor(tmp_path):
    original, cleaned = tmp_path / "orig.wav", tmp_path / "cleaned.wav"
    with (
        patch("modules.processing._polish_full_audio_step", side_effect=lambda wav, *a, **k: wav),
        patch.object(processing._post_neural_suppress, "apply_when_needed", return_value=(cleaned, False)) as suppress,
    ):
        processing._post_neural_stages(original, original, cleaned, tmp_path, 10.0, {"profile": {}}, {"post_neural_suppress": True})
    assert suppress.call_args.args[0] == original
    assert suppress.call_args.args[4] == {"profile": {}}


def test_the_suppressor_reads_the_print_source_only_when_a_stage_is_wanted(tmp_path):
    printed = tmp_path / "print.wav"
    strategy = {"defect_map": {}}
    with (
        patch.object(post_neural_suppress.event_repair, "print_source", return_value=printed) as source,
        patch.object(post_neural_suppress, "decide", return_value={"open": False, "why": "", "reading": {}}) as decide,
        patch.object(post_neural_suppress, "_wanted", return_value=(True, False, False)),
        patch.object(post_neural_suppress, "_record"),
    ):
        post_neural_suppress.apply_when_needed(tmp_path / "s.wav", tmp_path / "r.wav", tmp_path, {}, strategy)
    source.assert_called_once_with(tmp_path / "s.wav", tmp_path, strategy)
    assert decide.call_args.args[0] == printed
    with patch.object(post_neural_suppress.event_repair, "print_source") as unread:
        post_neural_suppress.apply_when_needed(tmp_path / "s.wav", tmp_path / "r.wav", tmp_path, {}, strategy)
    unread.assert_not_called()


def test_cathar_reference_suppressor_reads_the_print_source(tmp_path):
    strategy = {"profile": {}}
    printed = Path(tmp_path / "print.wav")
    with (
        patch("modules.cathar.filter_cathar_vhs_pipeline", return_value=tmp_path / "raw.wav"),
        patch("modules.modes.cathar.event_repair.print_source", return_value=printed) as source,
        patch("modules.modes.cathar.reference_suppressed", side_effect=lambda src, wav, _d: wav) as suppressed,
        patch("modules.processing._polish_full_audio_step", side_effect=lambda wav, *a, **k: wav),
        patch("modules.pause_floor.apply_when_needed", side_effect=lambda ref, wav, *a, **k: wav),
    ):
        step, _ = CatharMode().restore_step(strategy)
        step(tmp_path / "in.wav", tmp_path)
    source.assert_called_once_with(tmp_path / "in.wav", tmp_path, strategy)
    assert suppressed.call_args.args[0] == printed


@pytest.mark.parametrize("keys", [(True, False), (False, True)])
def test_pass_one_writes_the_defect_map_event_repair_reads(tmp_path, keys):
    with patch.object(two_pass.cfg, "TWO_PASS_DEFECT_MAP", keys[0]), patch.object(two_pass.cfg, "TWO_PASS_DEFECT_REPAIR", keys[1]):
        written = two_pass.write_defect_map(_original(tmp_path), tmp_path, None)
    assert written["version"] == event_repair.MAP_VERSION
    assert event_repair.read_map(tmp_path) is not None


@pytest.mark.usefixtures("group_engines")
def test_with_both_keys_off_pass_one_writes_no_defect_map(tmp_path):
    with (
        patch.object(two_pass.cfg, "TWO_PASS_DEFECT_MAP", False),
        patch.object(two_pass.cfg, "TWO_PASS_DEFECT_REPAIR", False),
        patch("modules.defect_map.defect_map_for") as built,
    ):
        assert two_pass.write_defect_map(_original(tmp_path), tmp_path, None) is None
    built.assert_not_called()
    assert not (tmp_path / event_repair.DEFECT_MAP_NAME).exists()


def _defect_keys(monkeypatch, keys):
    for name in ("TWO_PASS_DEFECT_REPAIR", "TWO_PASS_BUZZ_REPAIR", "TWO_PASS_BUZZ_TEMPLATE", "TWO_PASS_HUM_SUBTRACT"):
        monkeypatch.setattr(two_pass.cfg, name, keys.get(name, False))


def _kinds_reached(strategy):
    """The defect kinds whose consumer finds work in `strategy`: the buzz and hum stages' spans, event repair's map."""
    found = {kind for kind in ("buzz", "hum") if defect_span_apply.spans(strategy["defect_map"], kind, RATE, 10 * RATE, 1)}
    return found | ({"dropout"} if event_repair.active_map(strategy) is not None else set())


def _typed_map():
    spans = {"dropout": (RATE, RATE + 80), "buzz": (2 * RATE, 3 * RATE), "hum": (4 * RATE, 6 * RATE)}
    events = [{"type": kind, "start": lo, "end": hi, "channel": None, "severity": 0.5, "meta": {}} for kind, (lo, hi) in spans.items()]
    return {"version": 1, "sample_rate": RATE, "source_sha": "0" * 64, "events": events}


@pytest.mark.parametrize(
    "keys, kinds",
    [
        ({"TWO_PASS_BUZZ_REPAIR": True}, {"buzz"}),
        ({"TWO_PASS_BUZZ_TEMPLATE": True}, {"buzz"}),
        ({"TWO_PASS_HUM_SUBTRACT": True}, {"hum"}),
        ({"TWO_PASS_DEFECT_REPAIR": True}, {"dropout"}),
        ({"TWO_PASS_DEFECT_REPAIR": True, "TWO_PASS_BUZZ_REPAIR": True, "TWO_PASS_HUM_SUBTRACT": True}, {"dropout", "buzz", "hum"}),
    ],
)
def test_each_defect_key_brings_its_own_events_into_the_group_map(tmp_path, monkeypatch, keys, kinds):
    _defect_keys(monkeypatch, keys)
    (tmp_path / event_repair.DEFECT_MAP_NAME).write_text(json.dumps(_typed_map()), encoding="utf-8")
    group = two_pass.Group(("k",), [_scene(0, 10 * RATE)])
    mapped = two_pass_maps.group_defect_map(tmp_path / "two_pass", _original(tmp_path), group, (RATE, 0))
    assert {event["type"] for event in mapped["events"]} == kinds
    monkeypatch.setattr(two_pass, "_scan", lambda _s, engine: {"mode": engine})
    group.defect_map = mapped
    strategy = two_pass._scanned(group, "s.wav", "auto_pure_linear")
    # The buzz and hum stages read their spans from the strategy's map; the event repair only its own kinds.
    assert _kinds_reached(strategy) == kinds


def test_with_every_defect_key_off_a_group_takes_no_map(tmp_path, monkeypatch):
    _defect_keys(monkeypatch, {})
    (tmp_path / event_repair.DEFECT_MAP_NAME).write_text(json.dumps(_typed_map()), encoding="utf-8")
    group = two_pass.Group(("k",), [_scene(0, 10 * RATE)])
    assert two_pass_maps.group_defect_map(tmp_path / "two_pass", _original(tmp_path), group, (RATE, 0)) is None
