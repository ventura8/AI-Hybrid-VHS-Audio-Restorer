"""A clean pre-upgrade render must miss both the two-pass stamp and the suppressor WAV lookup."""

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from modules import control_curves, reference_suppress, two_pass, two_pass_group_presets, two_pass_reuse, two_pass_stamps, two_pass_switch

TABLE = "speech.loud noise_bias=1.5"


def _legacy_digest(table, binning):
    """The unversioned digest used by f1ff0dd4 and bda89d37."""
    rows = sorted((list(cell), entry) for cell, entry in table.items())
    if binning == "ear":
        rows.append(["binning", "ear"])
    return hashlib.sha256(json.dumps(rows).encode("utf-8")).hexdigest()[:10]


@pytest.mark.parametrize("binning", ["relative", "ear"])
def test_existing_suppressor_wav_is_only_reused_after_recalculation(tmp_path, monkeypatch, binning):
    table = control_curves.parse_table(TABLE)
    monkeypatch.setattr(control_curves, "TABLE", table)
    monkeypatch.setattr(control_curves, "BINNING", binning)
    monkeypatch.setattr(reference_suppress, "TWO_PASS_CONTROL_CURVES", True)
    monkeypatch.setattr(reference_suppress, "_timeline_for", lambda _folder: object())
    restored = tmp_path / "restored.wav"
    tags = {**reference_suppress._plan_tags(object()), "two_pass_control_curves": _legacy_digest(table, binning)}
    legacy = reference_suppress.target_for(restored, tmp_path, tags)
    cached = {legacy}
    monkeypatch.setattr(reference_suppress, "is_valid_audio", cached.__contains__)
    monkeypatch.setattr(reference_suppress.spectral_suppress, "matched_reference_or_none", Mock(return_value=restored))
    compute = Mock(side_effect=lambda _source, _restored, target, *_args: target)
    monkeypatch.setattr(reference_suppress, "_suppressed", compute)
    current = reference_suppress.suppress(restored, restored, tmp_path, {})
    assert current != legacy
    cached.add(current)
    assert reference_suppress.suppress(restored, restored, tmp_path, {}) == current
    compute.assert_called_once()


@pytest.mark.parametrize("binning", ["relative", "ear"])
def test_old_clean_group_marker_is_stale(tmp_path, monkeypatch, binning):
    config = {"two_pass_control_curves": True, "two_pass_control_table": TABLE, "two_pass_control_audibility": binning}
    monkeypatch.setattr(two_pass_stamps.cfg, "CONFIG", config)
    monkeypatch.setattr(two_pass, "configured_model_stamps", lambda _engine: [])
    monkeypatch.setattr(two_pass, "stamp_maps", lambda _group: [])
    group = two_pass.Group((0,), [], engine="cathar")
    old = two_pass_stamps.fingerprint([], 0, [0], [], [], two_pass_stamps.fingerprint(config))
    stamp = tmp_path / two_pass_stamps.FINGERPRINT
    stamp.write_text(old, encoding="utf-8")
    wanted = two_pass_reuse.digest(tmp_path, group.engine, {})
    two_pass_reuse.write_marker(tmp_path, wanted, True)
    assert two_pass_reuse.reusable(tmp_path, wanted)
    stamp.write_text(two_pass._group_stamp(group, 0, (), []), encoding="utf-8")
    assert not two_pass_reuse.reusable(tmp_path, two_pass_reuse.digest(tmp_path, group.engine, {}))


@pytest.mark.parametrize("enabled, text", [(False, ""), (False, TABLE), (True, ""), (True, "speech.loud noise_bias=0")])
def test_inactive_curves_keep_their_keys(monkeypatch, enabled, text):
    config = {"two_pass_control_curves": enabled, "two_pass_control_table": text}
    monkeypatch.setattr(two_pass_stamps.cfg, "CONFIG", config)
    assert two_pass_stamps.config_digest() == two_pass_stamps.fingerprint(config, two_pass_stamps.CHANNEL_REVISION)
    table = control_curves.default_table()
    assert control_curves.digest(table, "relative") == "5c27518cda"
    assert control_curves.digest(table, "ear") == _legacy_digest(table, "ear")


@pytest.mark.parametrize("enabled, text", [("false", TABLE), ("0", TABLE), (True, "speech.loud noise_bias=nan")])
def test_inactive_preset_overrides_keep_the_legacy_stamp(monkeypatch, enabled, text):
    monkeypatch.setattr(two_pass_stamps.cfg, "CONFIG", {})
    overrides = {"two_pass_control_curves": enabled, "two_pass_control_table": text}
    preset = {"engine": "cathar", "overrides": overrides}
    digest = two_pass_stamps.config_digest(overrides)
    assert digest == two_pass_stamps.config_digest({})
    old = two_pass_stamps.fingerprint("p", preset, {}, digest)
    assert two_pass_group_presets._preset_stamp("p", preset, {}) == old


def test_preset_enabling_curves_gets_a_new_stamp(monkeypatch):
    monkeypatch.setattr(two_pass_stamps.cfg, "CONFIG", {"two_pass_control_curves": False, "two_pass_control_table": TABLE})
    preset = {"engine": "cathar", "overrides": {"two_pass_control_curves": True}}
    old = two_pass_stamps.fingerprint("p", preset, {}, two_pass_stamps.config_digest())
    assert two_pass_group_presets._preset_stamp("p", preset, {}) != old


def test_alternate_overriding_the_zero_table_gets_a_new_stamp(tmp_path, monkeypatch):
    monkeypatch.setattr(two_pass_stamps.cfg, "CONFIG", {"two_pass_control_curves": True, "two_pass_control_table": ""})
    overrides = {"two_pass_control_table": "music.faint fill_db=2"}
    incumbent = SimpleNamespace(engine="cathar", strategy={})
    old = two_pass_stamps.fingerprint("cathar", overrides, {}, 44100, 1.0, two_pass_stamps.config_digest())
    prepare = Mock()
    monkeypatch.setattr(two_pass_switch, "fresh_dir", prepare)
    monkeypatch.setattr(two_pass_switch.sf, "info", lambda _path: SimpleNamespace(frames=44100))
    monkeypatch.setattr(two_pass_switch.presets, "write_overlay", Mock())
    monkeypatch.setattr(two_pass_switch.presets, "run_child", Mock())
    two_pass_switch._render_alternate(tmp_path / "in.wav", tmp_path / "region", incumbent, ("cathar", overrides, 1.0))
    assert prepare.call_args.args[1] != old
