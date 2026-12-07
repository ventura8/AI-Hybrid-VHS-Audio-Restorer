"""v1.5.2 review of `cathar_declip_first`: DC, a twice-run declip, the map's timeline and the cache's fingerprint."""

import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import modules.config as cfg
import modules.processing as processing
from modules import cathar, cathar_spans, declip_first, physical_repair
from tests.unit import cathar_repair_apl_audio as shared

RATE = 8000
CFG = {"highpass_hz": 45, "enable_adeclip": True, "enable_dc_block": True}


@pytest.fixture(name="on")
def _on(monkeypatch):
    monkeypatch.setattr(cfg, "CATHAR_DECLIP_FIRST", True)
    monkeypatch.setattr(cathar, "_require_cathar_binary", lambda: None)
    monkeypatch.setattr(cathar, "_declip_now", lambda strategy: True)
    return monkeypatch


def _tone(dc):
    t = np.arange(4 * RATE) / RATE
    wave = 0.88 * np.sin(2 * np.pi * 50.0 * t) + dc
    return np.stack([wave, wave], axis=1)


def test_the_declip_reads_the_source_without_its_dc_and_gives_it_back(tmp_path, on):
    source = tmp_path / "in.wav"
    sf.write(str(source), _tone(0.1), RATE, subtype="FLOAT")
    peaks = []

    def step(wav, work_dir, total_duration=None):
        samples, _rate = sf.read(str(wav), always_2d=True)
        peaks.append(float(np.max(samples[RATE:-RATE])))
        return Path(shutil.copy(wav, Path(work_dir) / "declipped.wav"))

    on.setattr(cathar, "_cathar_declip_step", step)
    wav = declip_first.apply(source, tmp_path, "cathar", {}, CFG)[0]
    assert peaks[0] < 0.95
    restored, _rate = sf.read(str(wav), always_2d=True)
    assert np.max(np.abs(restored - _tone(0.1))) < 1e-5


def test_physical_repair_does_not_declip_again_once_done(monkeypatch):
    """The plan `_around_cathar` and `_whole_file` run when the hybrid repair fails as a whole."""
    monkeypatch.setattr(physical_repair, "detect_mute_spans", lambda wav: 0)
    clipped = {"profile": {"has_clipping": True}}
    assert physical_repair._stage_plan(Path("in.wav"), clipped)["declip"]
    assert not physical_repair._stage_plan(Path("in.wav"), {**clipped, declip_first.DONE_KEY: True})["declip"]


def _shifted_strategy():
    return {"defect_map": shared.defect_map(shared.event("clip", 100, 120)), "precondition_filters": {"azimuth_delay_ms": 0.5}}


def test_the_cathar_path_reads_the_map_in_the_source_timeline(tmp_path, on):
    held = []
    on.setattr(cathar_spans, "active", _recording(cathar_spans.active, held))
    on.setattr(cathar, "_cathar_declip_step", lambda wav, work_dir, total_duration=None: Path(wav))
    strategy = _shifted_strategy()
    sf.write(str(tmp_path / "in.wav"), np.zeros((800, 2)), RATE, subtype="FLOAT")
    declip_first.apply(tmp_path / "in.wav", tmp_path, "cathar", strategy, CFG)
    assert held and all(seen is strategy["defect_map"] for seen in held)


def _recording(real, held):
    def active(defect_map, *args, **kwargs):
        held.append(defect_map)
        return real(defect_map, *args, **kwargs)

    return active


@pytest.mark.parametrize(
    "name, value",
    [
        ("CATHAR_DECLIP_THRESHOLD", 0.9),
        ("CATHAR_DECLIP_THRESHOLD_MODE", "detected"),
        ("CATHAR_DECLIP_METHOD", "social"),
        ("CATHAR_DECLIP_MODE", "detected"),
    ],
)
def test_the_fingerprint_follows_the_declip_inputs(monkeypatch, name, value):
    before = declip_first.fingerprint({})
    monkeypatch.setattr(cfg, name, value)
    assert declip_first.fingerprint({}) != before


def test_the_fingerprint_follows_the_clip_spans():
    one = {"defect_map": shared.defect_map(shared.event("clip", 100, 120))}
    two = {"defect_map": shared.defect_map(shared.event("clip", 100, 140))}
    assert declip_first.fingerprint(one) != declip_first.fingerprint(two)


def test_a_changed_threshold_names_another_preconditioned_file(tmp_path, on):
    names = []
    on.setattr(processing, "_filter_precondition_step", lambda wav, out, precond, total_duration=None: names.append(out.name) or out)
    on.setattr(cathar, "_cathar_declip_step", lambda wav, work_dir, total_duration=None: Path(wav))
    sf.write(str(tmp_path / "in.wav"), np.zeros((800, 2)), RATE, subtype="FLOAT")
    for threshold in (0.95, 0.9):
        on.setattr(cfg, "CATHAR_DECLIP_THRESHOLD", threshold)
        processing._resolve_preconditioned_audio(tmp_path, tmp_path / "in.wav", 1.0, "cathar", {"precondition_filters": dict(CFG)})
    assert names[0] != names[1]
