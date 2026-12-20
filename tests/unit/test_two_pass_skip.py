"""Skip a whole-tape candidate only when it is proven to be the incumbent's render."""

import json
from pathlib import Path

from modules import two_pass, two_pass_skip
from modules.two_pass_incumbent import Incumbent


def _map(folder, events):
    work = Path(folder).parent
    work.mkdir(parents=True, exist_ok=True)
    document = {"version": 2, "sample_rate": 8000, "events": events}
    (work / "defect_map.json").write_text(json.dumps(document), encoding="utf-8")


def _incumbent(tmp_path, engine="auto_pure_linear"):
    wav = tmp_path / "inc.wav"
    wav.write_bytes(b"x")
    return Incumbent(wav, {"mode": engine}, engine=engine)


def test_different_engine_is_never_skipped(tmp_path):
    folder = tmp_path / "two_pass"
    folder.mkdir()
    _map(folder, [])
    held = _incumbent(tmp_path)
    assert not two_pass_skip.same_as_incumbent("cathar", {"two_pass_whole_repair": True}, held, folder, tmp_path / "o.wav")


def test_missing_map_is_doubt_and_renders(tmp_path):
    folder = tmp_path / "two_pass"
    folder.mkdir()
    held = _incumbent(tmp_path)
    assert not two_pass_skip.same_as_incumbent("auto_pure_linear", {"two_pass_whole_repair": True}, held, folder, tmp_path / "o.wav")


def test_notch_spans_are_never_idle(tmp_path, monkeypatch):
    folder = tmp_path / "two_pass"
    folder.mkdir()
    _map(folder, [])
    held = _incumbent(tmp_path)
    monkeypatch.setattr(two_pass_skip.cfg, "CONFIG", {**two_pass_skip.cfg.CONFIG, "two_pass_notch_spans": False})
    assert not two_pass_skip.same_as_incumbent("auto_pure_linear", {"two_pass_notch_spans": True}, held, folder, tmp_path / "o.wav")


def test_idle_whole_repair_with_no_events_matches(tmp_path, monkeypatch):
    folder = tmp_path / "two_pass"
    folder.mkdir()
    _map(folder, [])
    held = _incumbent(tmp_path)
    monkeypatch.setattr(two_pass, "_scan", lambda *_a: held.strategy)
    monkeypatch.setattr(two_pass_skip.cfg, "CONFIG", {**two_pass_skip.cfg.CONFIG, "two_pass_whole_repair": False})
    monkeypatch.setattr(two_pass_skip.two_pass_maps, "with_tape_maps", lambda _f, _o, strategy: strategy)
    monkeypatch.setattr(two_pass_skip.two_pass_maps, "timeline_enabled", lambda *_a, **_k: False)
    assert two_pass_skip.same_as_incumbent("auto_pure_linear", {"two_pass_whole_repair": True}, held, folder, tmp_path / "o.wav")


def test_repairable_event_blocks_the_skip(tmp_path, monkeypatch):
    folder = tmp_path / "two_pass"
    folder.mkdir()
    _map(folder, [{"type": "click", "start": 10, "end": 20}])
    held = _incumbent(tmp_path)
    monkeypatch.setattr(two_pass_skip.cfg, "CONFIG", {**two_pass_skip.cfg.CONFIG, "two_pass_whole_repair": False})
    assert not two_pass_skip.same_as_incumbent("auto_pure_linear", {"two_pass_whole_repair": True}, held, folder, tmp_path / "o.wav")


def test_unknown_override_renders(tmp_path):
    folder = tmp_path / "two_pass"
    folder.mkdir()
    _map(folder, [])
    held = _incumbent(tmp_path)
    assert not two_pass_skip.same_as_incumbent("auto_pure_linear", {"cathar_alpha": 1.5}, held, folder, tmp_path / "o.wav")


def test_idle_hum_with_no_hum_matches(tmp_path, monkeypatch):
    folder = tmp_path / "two_pass"
    folder.mkdir()
    _map(folder, [])
    held = _incumbent(tmp_path)
    monkeypatch.setattr(two_pass_skip.cfg, "CONFIG", {**two_pass_skip.cfg.CONFIG, "two_pass_hum_subtract": False})
    monkeypatch.setattr(two_pass_skip.two_pass_maps, "with_tape_maps", lambda _f, _o, strategy: strategy)
    monkeypatch.setattr(two_pass_skip.two_pass_maps, "timeline_enabled", lambda *_a, **_k: False)
    overrides = {"two_pass_hum_subtract": True}
    assert two_pass_skip.same_as_incumbent("auto_pure_linear", overrides, held, folder, tmp_path / "o.wav")


def test_a_hum_event_blocks_the_hum_skip(tmp_path, monkeypatch):
    folder = tmp_path / "two_pass"
    folder.mkdir()
    _map(folder, [{"type": "hum", "start": 10, "end": 20}])
    held = _incumbent(tmp_path)
    monkeypatch.setattr(two_pass_skip.cfg, "CONFIG", {**two_pass_skip.cfg.CONFIG, "two_pass_hum_subtract": False})
    assert not two_pass_skip.same_as_incumbent("auto_pure_linear", {"two_pass_hum_subtract": True}, held, folder, tmp_path / "o.wav")
