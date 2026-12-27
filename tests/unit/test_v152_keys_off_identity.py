"""v1.5.1 behaviour pinned with the v1.5.2 keys off: the one-scene tape, declip first, notch spans, the tracked
print's ramps and the model switch each hand back what v1.5.1 had."""

import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import modules
from modules import declip_first, model_switch, notch_spans, processing, reference_suppress, two_pass, two_pass_maps

cfg = two_pass.cfg

V152_KEYS = ("TWO_PASS_WOW_CORRECT", "TWO_PASS_TRACKED_PRINT", "TWO_PASS_CONTROL_CURVES", "TWO_PASS_NOTCH_SPANS", "CATHAR_DECLIP_FIRST")


@pytest.fixture(name="keys_off")
def _keys_off(monkeypatch):
    for key in V152_KEYS:
        monkeypatch.setattr(cfg, key, False)


def _refuse(*args, **kwargs):
    raise AssertionError(f"called with {args} {kwargs}")


@pytest.mark.parametrize("mode", ["auto", "auto_pure_linear", "cathar", "hybrid"])
def test_one_scene_with_the_keys_off_writes_nothing(keys_off, monkeypatch, tmp_path, mode):
    del keys_off
    for name in ("_tape_scan", "render_incumbent", "_mux"):
        monkeypatch.setattr(two_pass, name, _refuse)
    monkeypatch.setattr(two_pass.wow_correct, "corrected_or_none", _refuse)
    monkeypatch.setattr(two_pass_maps, "write_analysis_timeline", _refuse)
    original = tmp_path / "original.wav"
    original.write_bytes(b"RIFF")
    segmentation = types.SimpleNamespace(scenes=[], rate=44100, events=[])
    assert two_pass.one_scene(mode, tmp_path, original, segmentation, ("v", "out", 10.0)) is False
    assert sorted(path.name for path in tmp_path.iterdir()) == ["original.wav"]


def test_single_pass_timeline_with_the_keys_off_writes_nothing(keys_off, monkeypatch, tmp_path):
    del keys_off
    monkeypatch.setattr(two_pass_maps, "write_analysis_timeline", _refuse)
    two_pass_maps.write_single_pass_timeline(tmp_path, tmp_path / "missing.wav")
    assert not list(tmp_path.iterdir())


STRATEGIES = [
    {},
    {"mode": "cathar", "defect_map": {"events": [{"kind": "clip", "start": 0, "end": 10}]}},
    {"cathar_repair_map": {"events": []}},
]


@pytest.mark.parametrize("mode", ["cathar", "cathar_vhs", "auto_pure_linear", "auto"])
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_declip_first_off_returns_its_inputs(keys_off, monkeypatch, tmp_path, mode, strategy):
    del keys_off
    monkeypatch.setattr(declip_first, "_runner", _refuse)
    source = tmp_path / "source.wav"
    precond = {"highpass_hz": 60, "enable_adeclip": True}
    result = declip_first.apply(source, tmp_path, mode, strategy, precond, 12.0)
    assert result[0] is source
    assert result[1] is precond
    assert result[2] is strategy
    assert precond == {"highpass_hz": 60, "enable_adeclip": True}
    assert not declip_first.done(strategy)
    assert not list(tmp_path.iterdir())


def test_precondition_fingerprint_with_declip_first_off_matches_v151(keys_off, monkeypatch, tmp_path):
    del keys_off
    precond = {"highpass_hz": 60, "enable_adeclip": True, "enable_dc_block": True}
    calls = []
    monkeypatch.setattr(processing, "_precondition_config_for", lambda mode, strategy: precond)
    monkeypatch.setattr(processing, "_filter_precondition_step", lambda *args, **kwargs: calls.append((args, kwargs)) or args[1])
    strategy = {"mode": "cathar"}
    source = tmp_path / "source.wav"
    clean, kept = processing._resolve_preconditioned_audio(tmp_path, source, 12.0, "cathar", strategy)
    digest = hashlib.sha256(json.dumps(precond, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    expected = tmp_path / f"preconditioned_{digest}_audio.wav"
    assert clean == expected
    assert kept is strategy
    assert calls == [((source, expected, precond), {"total_duration": 12.0})]


NOTCH_MAP = {"version": 2, "sample_rate": 44100, "events": [{"type": "hum", "start": 0, "end": 100}]}
SPAN_STRATEGIES = [None, {}, {notch_spans.MAP_KEY: NOTCH_MAP}]


def test_populated_notch_fixture_is_active_with_the_key_on(monkeypatch):
    """The off-path assertions need a map that would otherwise activate span gating."""
    monkeypatch.setattr(cfg, "TWO_PASS_NOTCH_SPANS", True)
    assert notch_spans.active(SPAN_STRATEGIES[-1])


@pytest.mark.parametrize("strategy", SPAN_STRATEGIES)
@pytest.mark.parametrize("kind", notch_spans.KINDS)
def test_notch_spans_off_return_their_input(keys_off, monkeypatch, tmp_path, strategy, kind):
    del keys_off
    monkeypatch.setattr(notch_spans, "_gated", _refuse)
    monkeypatch.setattr(notch_spans, "_spans_for", _refuse)
    source, notched = tmp_path / "source.wav", tmp_path / "notched.wav"
    assert not notch_spans.active(strategy)
    assert not notch_spans.skips(source, strategy, kind)
    assert notch_spans.apply_when_enabled(source, notched, strategy, kind) is notched


@pytest.mark.parametrize("strategy", SPAN_STRATEGIES)
def test_gated_surgical_off_is_the_v151_surgical_path(keys_off, monkeypatch, tmp_path, strategy):
    del keys_off
    surgical, guarded = tmp_path / "surgical.wav", tmp_path / "guarded.wav"
    calls = []
    monkeypatch.setattr(processing, "_pre_denoise_surgical_step", lambda *args, **kwargs: calls.append((args, kwargs)) or surgical)
    monkeypatch.setattr(processing._notch_ring_guard, "apply_when_enabled", lambda source, wav: guarded if wav == surgical else None)
    monkeypatch.setattr(notch_spans, "_gated", _refuse)
    source = tmp_path / "source.wav"
    assert processing._gated_surgical(source, tmp_path, 9.0, strategy, True) is guarded
    assert calls == [((source, tmp_path), {"total_duration": 9.0, "strategy": strategy, "hum_cancel": True})]


@pytest.mark.parametrize("frames", [1, 2, 50, 400])
def test_ramps_of_one_unit_scene_equal_the_plain_factor(frames):
    times = np.arange(frames) * (reference_suppress.HOP / 44100.0)
    np.testing.assert_allclose(reference_suppress.ramp(np.ones(frames), times), np.ones(frames), rtol=0, atol=1e-12)
    weights = reference_suppress.ramped_scenes(np.zeros(frames, dtype=np.int64), times)
    np.testing.assert_array_equal(weights.index, np.zeros_like(weights.index))
    np.testing.assert_array_equal(weights.weight[:, 0], np.ones(frames))
    np.testing.assert_array_equal(weights.weight[:, 1:], np.zeros_like(weights.weight[:, 1:]))


def test_tracked_print_off_is_the_plain_print(monkeypatch):
    monkeypatch.setattr(reference_suppress, "TWO_PASS_TRACKED_PRINT", False)
    monkeypatch.setattr(reference_suppress, "scene_raises", _refuse)
    times = np.arange(20) * 0.01
    scale, scenes, raises = reference_suppress._tracked("x.wav", object(), np.ones(5), (times, {}))
    np.testing.assert_array_equal(scale, np.ones(20))
    np.testing.assert_array_equal(scenes, np.zeros(20, dtype=np.int64))
    np.testing.assert_array_equal(raises, np.ones((1, 5)))


@pytest.mark.parametrize("strategy", [None, {}, {"profile": {"tonal_persistence": 0.2}}])
def test_model_switch_off_picks_no_model(strategy):
    assert model_switch.for_material("", strategy, 0.064) == ""
    assert model_switch.serves("", strategy, 0.064)


def test_run_or_off_runs_the_chain_fallback(monkeypatch):
    monkeypatch.setattr(model_switch, "in_switch_candidate", lambda: False)
    assert model_switch.run_or("", Path("in.wav"), Path("dir"), lambda: "chain", 20) == "chain"


@pytest.mark.parametrize("model", model_switch.CHOICES)
def test_run_or_outside_a_candidate_keeps_the_chain_fallback(monkeypatch, model):
    monkeypatch.setattr(model_switch, "in_switch_candidate", lambda: False)
    seen = []
    fake = types.SimpleNamespace(denoise_or=lambda *args: seen.append(args) or args[2]())
    monkeypatch.setitem(sys.modules, "modules.dfn_denoise", fake)
    monkeypatch.setitem(sys.modules, "modules.historical_music_denoise", fake)
    monkeypatch.setattr(modules, "dfn_denoise", fake, raising=False)
    monkeypatch.setattr(modules, "historical_music_denoise", fake, raising=False)

    def chain():
        return "chain"

    assert model_switch.run_or(model, Path("in.wav"), Path("dir"), chain, 20) == "chain"
    assert seen[0][2] is chain
