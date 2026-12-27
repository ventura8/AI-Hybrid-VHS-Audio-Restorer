"""Skip a whole-tape candidate only when it is proven to be the incumbent's render."""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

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


def _wav(path, channels):
    sf.write(str(path), np.zeros((16, channels), dtype=np.float32), 8000, subtype="FLOAT")
    return path


def test_planned_apl_is_skipped_on_a_mono_source_whose_incumbent_is_stereo(tmp_path, monkeypatch):
    folder = tmp_path / "two_pass"
    folder.mkdir()
    original = _wav(tmp_path / "o.wav", 1)
    held = Incumbent(_wav(tmp_path / "inc.wav", 2), {"mode": "auto_pure_linear"}, engine="auto_pure_linear")
    monkeypatch.setattr(two_pass_skip.cfg, "CONFIG", {**two_pass_skip.cfg.CONFIG, "pause_floor_hf_cut_db": 12.0})
    monkeypatch.setattr(two_pass_skip.two_pass_maps, "with_tape_maps", lambda _f, _o, strategy: strategy)
    monkeypatch.setattr(two_pass_skip.two_pass_maps, "timeline_enabled", lambda *_a, **_k: False)
    assert two_pass_skip.same_as_incumbent("auto_pure_linear", {"pause_floor_hf_cut_db": 14.9}, held, folder, original)


@pytest.mark.parametrize(
    ("engine", "orig_ch", "inc_ch"),
    [("auto_pure_linear", 2, 2), ("auto_pure_linear", 1, 1), ("cathar", 1, 2)],
)
def test_pause_floor_cut_override_is_not_skipped_outside_mono_upmixed_apl(tmp_path, monkeypatch, engine, orig_ch, inc_ch):
    folder = tmp_path / "two_pass"
    folder.mkdir()
    original = _wav(tmp_path / "o.wav", orig_ch)
    held = Incumbent(_wav(tmp_path / "inc.wav", inc_ch), {"mode": engine}, engine=engine)
    monkeypatch.setattr(two_pass_skip.cfg, "CONFIG", {**two_pass_skip.cfg.CONFIG, "pause_floor_hf_cut_db": 12.0})
    assert not two_pass_skip.same_as_incumbent(engine, {"pause_floor_hf_cut_db": 14.9}, held, folder, original)


def test_unreadable_audio_blocks_the_mono_pause_floor_skip(tmp_path, monkeypatch):
    folder = tmp_path / "two_pass"
    folder.mkdir()
    held = _incumbent(tmp_path)
    monkeypatch.setattr(two_pass_skip.cfg, "CONFIG", {**two_pass_skip.cfg.CONFIG, "pause_floor_hf_cut_db": 12.0})
    overrides = {"pause_floor_hf_cut_db": 14.9}
    assert not two_pass_skip.same_as_incumbent("auto_pure_linear", overrides, held, folder, tmp_path / "missing.wav")


@pytest.mark.parametrize(
    "shapes, engine, same",
    [
        (("flat",), "auto_pure_linear", True),
        (("flat", "shelf"), "auto_pure_linear", False),
        ((), "auto_pure_linear", False),
        (("flat",), "cathar", False),
    ],
)
def test_the_shelf_cut_is_idle_only_after_a_flat_fill(tmp_path, monkeypatch, shapes, engine, same):
    """planned_apl on a tape the suppressor skipped: the fill is flat, so its shelf's cut moves no sample."""
    folder = tmp_path / "two_pass"
    held = _incumbent(tmp_path, engine)
    held.folder = folder / "incumbent"
    ran = {(held.folder / f"stage{index}").resolve(): shape for index, shape in enumerate(shapes)}
    monkeypatch.setattr(two_pass_skip.pause_floor, "_RAN", ran)
    monkeypatch.setattr(two_pass_skip, "_same_plan", lambda *_a: True)
    assert two_pass_skip.same_as_incumbent(engine, {"pause_floor_hf_cut_db": 14.9}, held, folder, tmp_path / "o.wav") is same
