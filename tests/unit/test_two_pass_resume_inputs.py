"""Resume against the marker written by the child and the detector used by its suppressor."""

import json

import pytest

import modules.two_pass_cathar_auto as repair
import modules.two_pass_presets as presets
from modules import channel_match, config, defect_map, reference_suppress, track_flip, two_pass, two_pass_stamps, utils


@pytest.mark.parametrize(
    ("engine", "explicit", "audible_only", "kept"),
    [
        (presets.CATHAR, "true", False, False),
        (presets.APL, "false", False, False),
        (presets.APL, "true", True, False),
        (presets.APL, "true", False, True),
    ],
)
def test_parent_accepts_child_marker_after_map_filtering(tmp_path, monkeypatch, engine, explicit, audible_only, kept):
    source = tmp_path / "source.wav"
    event = {"type": "click", "start": 10, "end": 20, "meta": {"audible": False}}
    strategy = {"mode": engine, repair.MAP_KEY: {"version": 2, "sample_rate": 8000, "events": [event]}}
    overrides = {repair.EXPLICIT_KEY: explicit, "two_pass_repair_audible_only": audible_only}
    overlay = presets.write_overlay(tmp_path, {}, overrides)
    wav = tmp_path / engine / "clean.wav"

    def fake_chain(_processing, _paths, _engine, effective, _duration):
        assert (repair.MAP_KEY in effective) is kept
        wav.write_bytes(b"clean")
        return wav

    monkeypatch.setattr(two_pass, "_chain", fake_chain)
    monkeypatch.setattr(config, "TWO_PASS_CATHAR_REPAIR_FOR_APL", True)
    with monkeypatch.context() as child:
        child.setattr(config, "TWO_PASS_CATHAR_REPAIR_FOR_APL", explicit == "true")
        child.setattr(config, "TWO_PASS_REPAIR_AUDIBLE_ONLY", audible_only)
        result = two_pass._render_now(source, tmp_path, engine, strategy, 1.0)
        (tmp_path / presets.RESULT_NAME).write_text(str(result), encoding="utf-8")
    monkeypatch.setattr(utils, "run_command_with_progress", lambda *_a, **_kw: pytest.fail("restarted a clean child"))
    assert presets.run_child(source, tmp_path, engine, strategy, overlay) == wav
    assert repair.MAP_KEY in strategy


def test_old_linear_map_is_rejected_only_with_cap_enabled(tmp_path, monkeypatch):
    def legacy_constants(module):
        values = constants(module)
        if module is track_flip:
            values.pop("DETECTOR_REVISION", None)
        return values

    constants = defect_map._constants
    monkeypatch.setattr(config, "TWO_PASS_LINEAR_HISS_CAP", True)
    with monkeypatch.context() as old:
        old.setattr(defect_map, "_constants", legacy_constants)
        held = defect_map.settings_digest()
        repair_digest = defect_map.settings_digest(linear=False)
    data = {"version": defect_map.VERSION, "source_sha": "abc", "settings": held, "events": [], "sample_rate": 8000}
    (tmp_path / defect_map.CACHE_NAME).write_text(json.dumps(data), encoding="utf-8")
    assert defect_map.load(tmp_path, sha="abc") is None
    assert defect_map.settings_digest(linear=False) == repair_digest


@pytest.mark.parametrize("enabled", [False, True])
def test_cap_revises_only_affected_suppressor_outputs(tmp_path, monkeypatch, enabled):
    monkeypatch.setattr(reference_suppress, "TWO_PASS_LINEAR_HISS_CAP", enabled)
    tags = {"two_pass_linear_hiss_cap_hz": reference_suppress.TWO_PASS_LINEAR_HISS_CAP_HZ} if enabled else {}
    old = reference_suppress.target_for("input.wav", tmp_path, tags)
    current = reference_suppress.target_for("input.wav", tmp_path, reference_suppress._linear_tags())
    assert (current != old) is enabled


@pytest.mark.parametrize("enabled", [False, True])
def test_cap_revises_only_affected_render_stamps(monkeypatch, enabled):
    monkeypatch.setattr(config, "TWO_PASS_TRACKED_PRINT", True)
    monkeypatch.setattr(config, "TWO_PASS_LINEAR_HISS_CAP", enabled)
    settings = {k: v for k, v in config.CONFIG.items() if k not in two_pass_stamps.NON_RENDER_KEYS}
    legacy = two_pass_stamps.fingerprint(settings, channel_match.REVISION)
    assert (two_pass_stamps.config_digest() != legacy) is enabled


@pytest.mark.parametrize("overrides", [{}, {"cathar_alpha": 1.5}])
def test_preset_retires_receipts_from_before_overlay_verification(monkeypatch, overrides):
    monkeypatch.setattr(config, "TWO_PASS_TRACKED_PRINT", False)
    preset = {"engine": presets.CATHAR, "overrides": overrides}
    legacy = two_pass_stamps.fingerprint("local", preset, {}, two_pass_stamps.config_digest())
    assert two_pass._preset_stamp("local", preset, {}) != legacy


@pytest.mark.parametrize("enabled", [False, True])
def test_child_only_cap_invalidates_preset_receipts(monkeypatch, enabled):
    monkeypatch.setattr(config, "TWO_PASS_TRACKED_PRINT", True)
    monkeypatch.setattr(config, "TWO_PASS_LINEAR_HISS_CAP", False)
    overrides = {"two_pass_linear_hiss_cap": "true" if enabled else "false"}
    preset = {"engine": presets.CATHAR, "overrides": overrides}
    before = two_pass._preset_stamp("linear", preset, {})
    monkeypatch.setattr(track_flip, "DETECTOR_REVISION", track_flip.DETECTOR_REVISION + 1)
    assert (two_pass._preset_stamp("linear", preset, {}) != before) is enabled
