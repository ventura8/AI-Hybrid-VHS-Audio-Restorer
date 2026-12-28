"""v1.5.2: cathar's declip ahead of the high-passes (`cathar_declip_first`, `modules/declip_first.py`)."""

import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import modules.config as cfg
import modules.processing as processing
from modules import cathar, cathar_repair_apl, cathar_spans, declip_first, declip_threshold
from tests.unit import cathar_repair_apl_audio as shared

CFG = {"highpass_hz": 45, "enable_adeclip": True, "enable_dc_block": True}


@pytest.fixture(name="on")
def _on(monkeypatch):
    monkeypatch.setattr(cfg, "CATHAR_DECLIP_FIRST", True)
    monkeypatch.setattr(cathar, "_require_cathar_binary", lambda: None)
    return monkeypatch


def _declip_into(seen):
    def step(source, work_dir, threshold=None, total_duration=None):
        seen.append((Path(source), Path(work_dir), total_duration, threshold))
        return Path(shutil.copy(source, Path(work_dir) / "declipped.wav"))

    return step


def _source(path, samples=None, rate=8000):
    sf.write(str(path), np.zeros((800, 2)) if samples is None else samples, rate, subtype="FLOAT")
    return path


def test_off_hands_back_the_same_objects(tmp_path):
    strategy = {"has_clipping": True}
    result = declip_first.apply(tmp_path / "in.wav", tmp_path, "cathar", strategy, CFG)
    assert (result[0], (result[1] is CFG)) == (tmp_path / "in.wav", True)
    assert result[2] is strategy
    assert not declip_first.done(strategy)
    assert not declip_first.done(None)


def test_cathar_declips_first_and_drops_the_graph_adeclip(tmp_path, on):
    seen = []
    on.setattr(cathar, "_declip_now", lambda strategy: True)
    on.setattr(cathar, "_cathar_declip_step", _declip_into(seen))
    wav, precond, strategy = declip_first.apply(_source(tmp_path / "in.wav"), tmp_path, "cathar", {"a": 1}, CFG, 9.0)
    assert wav == tmp_path / "declip_first" / "declipped.wav"
    assert seen == [(tmp_path / "in.wav", tmp_path / "declip_first", 9.0, declip_threshold.DETECTED)]
    expected = {**CFG, "enable_adeclip": False, "declip_first": declip_first.fingerprint({"a": 1})}
    assert (precond, bool(CFG["enable_adeclip"]), bool(declip_first.done(strategy))) == (expected, True, True)
    assert strategy["a"] == 1


@pytest.mark.parametrize("mode", ["cathar", "hybrid", "auto_pure_linear"])
def test_nothing_to_declip_or_another_mode_changes_nothing(tmp_path, on, mode):
    on.setattr(cathar, "_declip_now", lambda strategy: mode != "cathar")
    strategy = {}
    result = declip_first.apply(tmp_path / "in.wav", tmp_path, mode, strategy, CFG)
    assert result[1] is CFG
    assert result[2] is strategy


def test_a_failed_declip_is_skipped_alone(tmp_path, on):
    def boom(*_args, **_kwargs):
        raise RuntimeError("cathar failed")

    on.setattr(cathar, "_declip_now", lambda strategy: True)
    on.setattr(cathar, "_cathar_declip_step", boom)
    strategy = {}
    result = declip_first.apply(tmp_path / "in.wav", tmp_path, "cathar_vhs", strategy, CFG)
    assert result == (tmp_path / "in.wav", CFG, strategy)


def _clip_strategy():
    return {"cathar_repair_map": shared.defect_map(shared.event("clip", 100, 120), shared.event("click", 10, 20))}


def test_apl_declips_the_clip_events_first(tmp_path, on):
    on.setattr(cfg, "TWO_PASS_CATHAR_REPAIR_FOR_APL", True)
    seen = []

    def run(current, work_dir, context, threshold=None):
        seen.append((cathar_spans.mode("declip"), context, threshold))
        return current

    on.setattr(cathar_repair_apl, "run_declip", run)
    source = _source(tmp_path / "in.wav")
    wav, precond, strategy = declip_first.apply(source, tmp_path, "auto_pure_linear", _clip_strategy(), CFG, 4.0)
    assert wav == source
    assert not precond["enable_adeclip"]
    assert (seen[0][2], seen[0][0], seen[0][1][1]) == (declip_threshold.DETECTED, cathar_spans.EVENTS, 4.0)
    assert declip_first.done(strategy)


def test_apl_without_clip_events_or_declip_changes_nothing(tmp_path, on):
    on.setattr(cfg, "TWO_PASS_CATHAR_REPAIR_FOR_APL", True)
    clicks = {"cathar_repair_map": shared.defect_map(shared.event("click", 10, 20))}
    assert declip_first.apply(tmp_path / "in.wav", tmp_path, "auto_pure_linear", clicks, CFG)[2] is clicks
    on.setattr(cfg, "CATHAR_ENABLE_DECLIP", False)
    strategy = _clip_strategy()
    assert declip_first.apply(tmp_path / "in.wav", tmp_path, "auto_pure_linear", strategy, CFG)[2] is strategy


def test_the_hybrid_does_not_declip_again_and_names_the_clips(tmp_path, monkeypatch):
    marked = {declip_first.DONE_KEY: True}
    assert cathar_repair_apl.run_declip(tmp_path / "in.wav", tmp_path, (marked, None)) == tmp_path / "in.wav"
    assert cathar_repair_apl._declipped_first(marked) == set(cathar_spans.STAGES["declip"][0])
    assert cathar_repair_apl._declipped_first({}) == set()
    monkeypatch.setattr(cathar, "_require_cathar_binary", lambda: None)
    monkeypatch.setattr(cathar_repair_apl, "STEPS", ())
    _out, kinds = cathar_repair_apl._run(tmp_path / "in.wav", tmp_path / "w", shared.defect_map(), (marked, None))
    assert "clip" in kinds


def test_the_cathar_chain_skips_its_declip_once_done(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(cathar, "_require_cathar_binary", lambda: None)
    monkeypatch.setattr(cathar, "_declip_now", lambda strategy: True)
    monkeypatch.setattr(cathar, "_cathar_precondition_pass", lambda current, *_a, **_k: current)
    monkeypatch.setattr(cathar, "_cathar_repair_pass", lambda current, *_a, **kwargs: seen.append(kwargs["declip"]) or current)
    monkeypatch.setattr(
        cathar,
        "_material_settings",
        lambda strategy: {"deplosive": True, "dewind_cutoff": 80, "repair": True, "noiseprint": False, "deesser": False},
    )
    monkeypatch.setattr(cathar, "_measured_dehum_centre", lambda strategy: 0.0)
    monkeypatch.setattr(cathar, "_split_band_wanted", lambda: True)
    monkeypatch.setattr(cathar, "_cathar_denoise_split", lambda current, *_a: current)
    monkeypatch.setattr(cathar, "_cathar_polish_pass", lambda current, *_a, **_k: current)
    for strategy in ({}, {declip_first.DONE_KEY: True}):
        cathar.filter_cathar_vhs_pipeline(tmp_path / "in.wav", tmp_path, strategy=strategy)
    assert seen == [True, False]


def test_preconditioning_reads_the_declipped_source_and_config(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(
        processing, "_filter_precondition_step", lambda wav, out, precond, total_duration=None: seen.append((wav, precond)) or out
    )
    strategy = {"precondition_filters": dict(CFG)}
    assert processing._resolve_preconditioned_audio(tmp_path, tmp_path / "in.wav", 3.0, "cathar", strategy)[1] is strategy
    monkeypatch.setattr(cfg, "CATHAR_DECLIP_FIRST", True)
    monkeypatch.setattr(cathar, "_declip_now", lambda strategy: True)
    monkeypatch.setattr(cathar, "_require_cathar_binary", lambda: None)
    monkeypatch.setattr(cathar, "_cathar_declip_step", _declip_into([]))
    out, marked = processing._resolve_preconditioned_audio(tmp_path, _source(tmp_path / "in.wav"), 3.0, "cathar", strategy)
    assert (seen[0], seen[1][0], (out != seen[0][0]), bool(declip_first.done(marked))) == (
        (tmp_path / "in.wav", CFG),
        tmp_path / "declip_first" / "declipped.wav",
        True,
        True,
    )
    assert not seen[1][1]["enable_adeclip"]


def test_the_key_defaults_off():
    assert cfg.CATHAR_DECLIP_FIRST is False
