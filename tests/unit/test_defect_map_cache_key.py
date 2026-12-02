"""The defect map's cache is keyed on the detectors' settings too (review finding 12)."""

import numpy as np
import soundfile as sf

from modules import defect_impulses, defect_map

RATE = 44100


def _source(tmp_path):
    path = tmp_path / "tape.wav"
    sf.write(str(path), (0.01 * np.random.default_rng(2).standard_normal((RATE, 2))).astype(np.float32), RATE, subtype="FLOAT")
    return path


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
