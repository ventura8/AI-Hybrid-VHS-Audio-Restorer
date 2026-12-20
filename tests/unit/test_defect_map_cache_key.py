"""The defect map's cache is keyed on the detectors' settings too (review finding 12)."""

from types import SimpleNamespace

import numpy as np
import soundfile as sf

from modules import defect_impulses, defect_map

RATE = 44100


def _source(tmp_path, seconds=1):
    path = tmp_path / "tape.wav"
    sf.write(str(path), (0.01 * np.random.default_rng(2).standard_normal((seconds * RATE, 2))).astype(np.float32), RATE, subtype="FLOAT")
    return path


def test_cache_follows_the_supplied_track_analysis(tmp_path, monkeypatch):
    monkeypatch.setattr(defect_map.cfg, "TWO_PASS_LINEAR_HISS_CAP", True)
    source = _source(tmp_path, 10)
    centres = np.geomspace(60.0, 20000.0, 40)
    floor = np.full((100, len(centres)), -80.0)
    floor[50:] = np.where(centres < 10000.0, -50.0, -95.0)
    rows = {"floor_db": floor, "hum_db": np.zeros(100), "hum_hz": np.full(100, 50.0)}
    analysis = SimpleNamespace(rate=RATE, hop=RATE // 10, centres=centres, rows=rows)
    assert not defect_map.events_of(defect_map.defect_map_for(source, tmp_path), "linear")
    assert defect_map.events_of(defect_map.defect_map_for(source, tmp_path, analysis), "linear")
    floor[:] = -80.0
    assert not defect_map.events_of(defect_map.defect_map_for(source, tmp_path, analysis), "linear")


def test_a_cached_map_is_reused_only_under_the_same_hop(tmp_path, monkeypatch):
    source = _source(tmp_path)
    built = defect_map.defect_map_for(source, tmp_path)
    assert built["version"] == defect_map.VERSION == 2
    assert built["settings"] == defect_map.settings_digest()
    assert defect_map.load(tmp_path, source) == built
    monkeypatch.setattr(defect_map.cfg, "TWO_PASS_HOP_MS", defect_map.cfg.TWO_PASS_HOP_MS * 2)
    assert defect_map.load(tmp_path, source) is None


def test_a_detector_constant_or_the_critical_level_moves_the_digest(monkeypatch):
    first = defect_map.settings_digest()
    monkeypatch.setattr(defect_impulses, "REVIEW_PROBE_CONSTANT", 123.0, raising=False)
    second = defect_map.settings_digest()
    monkeypatch.setattr(defect_map.defect_audibility.hiss_floor, "L_CRIT_DB", 99.0)
    assert len({first, second, defect_map.settings_digest()}) == 3


def test_a_map_cached_before_the_settings_key_is_rebuilt(tmp_path):
    source = _source(tmp_path)
    built = defect_map.defect_map_for(source, tmp_path)
    defect_map.write({key: value for key, value in built.items() if key != "settings"}, tmp_path)
    assert defect_map.load(tmp_path, source) is None
    assert defect_map.defect_map_for(source, tmp_path)["settings"] == defect_map.settings_digest()
