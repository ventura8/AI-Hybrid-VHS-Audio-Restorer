"""Verified repair wiring: engines skip a second repair, the print reads the repaired source, cathar spans skip."""

import numpy as np
import soundfile as sf

import modules.config as cfg
from modules import cathar_spans, event_repair, hum_subtract, verified_repair

RATE = 8000


def _map():
    event = {"type": "click", "start": 100, "end": 108, "channel": None, "severity": 1.0, "meta": {}}
    hum = {"type": "hum", "start": 200, "end": 400, "channel": None, "severity": 10.0, "meta": {}}
    return {"version": 2, "sample_rate": RATE, "events": [event, hum]}


def _marked():
    return {"defect_map": _map(), verified_repair.DONE_KEY: True, verified_repair.MAP_KEY: _map()}


def test_hum_subtract_skips_when_verified_repair_already_ran(tmp_path, monkeypatch):
    monkeypatch.setattr(hum_subtract, "TWO_PASS_HUM_SUBTRACT", True)
    source = tmp_path / "source.wav"
    source.write_bytes(b"RIFF")
    assert hum_subtract.apply_when_needed(source, tmp_path, _marked()) is source


def test_print_source_keeps_the_already_repaired_source(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_REPAIR_BEFORE_PRINT", True)
    source = tmp_path / "source.wav"
    audio = np.zeros((RATE, 2), dtype=np.float32)
    sf.write(str(source), audio, RATE, subtype="FLOAT")
    assert event_repair.print_source(source, tmp_path, _marked()) == source


def test_cathar_repair_stages_skip_when_verified_repair_is_on(monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_VERIFIED_REPAIR", True)
    with cathar_spans.active(_map()):
        modes = [cathar_spans.mode(stage) for stage in cathar_spans.STAGES]
    assert modes == [cathar_spans.SKIP] * len(cathar_spans.STAGES)


def test_cathar_repair_stages_keep_event_mode_with_the_key_off(monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_VERIFIED_REPAIR", False)
    with cathar_spans.active(_map()):
        assert cathar_spans.mode("declick") == cathar_spans.EVENTS
