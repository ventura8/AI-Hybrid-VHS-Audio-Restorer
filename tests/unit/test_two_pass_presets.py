"""Two-pass setting presets: config parsing, the overlay, the child entry point and the gate's choice among them."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import soundfile as sf

import modules.two_pass_presets as presets
from modules import (
    analysis_timeline,
    config,
    memory_guard,
    preset_render,
    two_pass,
    two_pass_group_presets,
    two_pass_reuse,
    two_pass_stamps,
)
from tests.unit.test_two_pass_incumbent import _incumbent_run
from tests.unit.two_pass_fakes import load_child_config

pytestmark = pytest.mark.usefixtures("group_engines")

KNOWN = {"pause_floor_fill_db", "cathar_alpha", "two_pass_enable"}


def _record(folder, wav):
    (Path(folder) / presets.RESULT_NAME).write_text(str(wav), encoding="utf-8")


def _group_preset(folder, name, overrides):
    strategy = {"mode": "cathar"}
    group = two_pass.Group((0,), [], pieces=[(50, 150, 0), (300, 400, 100)], strategies={"cathar": strategy})
    preset = {"engine": "cathar", "overrides": overrides}
    return two_pass_group_presets._preset_render(group, folder / "source.wav", folder, name, preset)


@pytest.mark.parametrize("setting", ["two_pass_tracked_print", "two_pass_control_curves"])
def test_group_preset_requests_timeline_and_retires_old_receipt(tmp_path, monkeypatch, setting):
    monkeypatch.setattr(config, "TWO_PASS_TRACKED_PRINT", False)
    monkeypatch.setattr(config, "TWO_PASS_CONTROL_CURVES", False)
    monkeypatch.setattr(presets, "run_child", lambda _source, folder, *_args: folder)
    overrides = {setting: "true"}
    folder = tmp_path / "two_pass" / "group_00"
    child = _group_preset(folder, "local", overrides)
    timeline = analysis_timeline.find(child)
    assert timeline == folder / analysis_timeline.FILE_NAME
    assert json.loads(timeline.read_text(encoding="utf-8"))["pieces"] == [[50, 150, 0], [300, 400, 100]]
    preset = {"engine": "cathar", "overrides": overrides}
    legacy = two_pass_stamps.fingerprint("local", preset, {"mode": "cathar"}, two_pass.config_digest(overrides))
    assert (child / two_pass_stamps.FINGERPRINT).read_text(encoding="utf-8") != legacy


def test_group_child_folders_distinguish_case_on_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(presets, "run_child", lambda _source, folder, *_args: folder.name.casefold())
    first = _group_preset(tmp_path / "a", "Mix", {"cathar_alpha": 1.5})
    second = _group_preset(tmp_path / "b", "MIX", {"cathar_alpha": 1.25})
    assert first != second


def test_run_child_names_the_overlay_and_reads_its_result(tmp_path, monkeypatch):
    from modules import utils

    wav = tmp_path / "out.wav"
    wav.write_bytes(b"x")
    seen = {}

    def fake(cmd, env=None, description=None, **_kwargs):
        seen.update(cmd=cmd, description=description, env=env)
        (tmp_path / "cathar").mkdir()
        two_pass_reuse.write_marker(tmp_path / "cathar", two_pass_reuse.digest(tmp_path, "cathar", {"mode": ("a",)}), True)
        _record(tmp_path, wav)

    monkeypatch.setattr(utils, "run_command_with_progress", fake)
    overlay = presets.write_overlay(tmp_path, {}, {})
    assert presets.run_child(tmp_path / "s.wav", tmp_path, "cathar", {"mode": ("a",)}, overlay) == wav
    assert seen["env"][config.CONFIG_ENV] == str((tmp_path / "config.yaml").resolve())
    assert presets.load_strategy(tmp_path / presets.STRATEGY_NAME) == {"mode": ("a",)}
    monkeypatch.setattr(utils, "run_command_with_progress", lambda *a, **k: pytest.fail("reran"))
    assert presets.run_child(tmp_path / "s.wav", tmp_path, "cathar", {"mode": ("a",)}, overlay) == wav


@pytest.mark.parametrize(("clean", "strategy"), [(False, {}), (None, {}), (True, {"mode": "other"})])
def test_child_receipt_requires_a_clean_matching_marker_on_resume(tmp_path, monkeypatch, clean, strategy):
    from modules import utils

    old, new = tmp_path / "old.wav", tmp_path / "new.wav"
    old.write_bytes(b"old")
    new.write_bytes(b"new")
    _record(tmp_path, old)
    if clean is not None:
        (tmp_path / "cathar").mkdir()
        two_pass_reuse.write_marker(tmp_path / "cathar", two_pass_reuse.digest(tmp_path, "cathar", strategy), clean)
    monkeypatch.setattr(utils, "run_command_with_progress", lambda *a, **k: _record(tmp_path, new))
    assert presets.run_child(tmp_path / "s.wav", tmp_path, "cathar", {}, tmp_path / "config.yaml") == new


def test_cached_child_receipt_rejects_a_malformed_overlay(tmp_path, monkeypatch):
    from modules import utils

    wav = tmp_path / "old.wav"
    wav.write_bytes(b"old")
    _record(tmp_path, wav)
    (tmp_path / "cathar").mkdir()
    two_pass_reuse.write_marker(tmp_path / "cathar", two_pass_reuse.digest(tmp_path, "cathar", {}), True)
    overlay = tmp_path / presets.OVERLAY_NAME
    overlay.write_text("invalid: [", encoding="utf-8")
    monkeypatch.setattr(utils, "run_command_with_progress", lambda *_a, **_k: pytest.fail("child reran"))
    with pytest.raises(memory_guard.VanishedWorkFile, match="unreadable preset overlay"):
        presets.run_child(tmp_path / "s.wav", tmp_path, "cathar", {}, overlay)


def test_run_child_raises_on_failure_or_no_output(tmp_path, monkeypatch):
    from modules import utils

    def boom(*_a, **_k):
        raise subprocess.CalledProcessError(1, ["x"])

    monkeypatch.setattr(utils, "run_command_with_progress", boom)
    with pytest.raises(RuntimeError, match="failed"):
        presets.run_child(tmp_path / "s.wav", tmp_path, "cathar", {}, tmp_path / "c.yaml")
    monkeypatch.setattr(utils, "run_command_with_progress", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="no output"):
        presets.run_child(tmp_path / "s.wav", tmp_path, "cathar", {}, tmp_path / "c.yaml")


def test_preset_render_entry_point(tmp_path, monkeypatch):
    from modules import batch_parent

    strategy = tmp_path / "strategy.json"
    presets.dump_strategy({"mode": "cathar"}, strategy)
    calls = {}

    def fake_render(source, folder, engine, strat, duration):
        calls.update(args=(source, folder, engine, strat, duration))
        out = folder / "r.wav"
        out.write_bytes(b"x")
        return out

    monkeypatch.setattr(two_pass, "render", fake_render)
    monkeypatch.setattr(batch_parent, "start_watchdog", lambda stop: calls.update(watched=True))
    monkeypatch.setenv("AI_RESTORE_EVENT_LOG", str(tmp_path))
    load_child_config(monkeypatch, presets.write_overlay(tmp_path, {}, {}))
    assert (preset_render.main([str(tmp_path / "s.wav"), str(tmp_path), "cathar", str(strategy), "3.5"]), calls["args"][2:]) == (
        0,
        ("cathar", {"mode": "cathar"}, 3.5),
    )
    assert calls["watched"]
    assert "AI_RESTORE_EVENT_LOG" not in os.environ
    assert presets.read_result(tmp_path) == (tmp_path / "r.wav").resolve()


def test_preset_render_without_a_duration(tmp_path, monkeypatch):
    from modules import batch_parent

    strategy = tmp_path / "strategy.json"
    presets.dump_strategy({}, strategy)
    seen = []
    monkeypatch.setattr(two_pass, "render", lambda s, folder, e, st, duration: seen.append(duration) or (folder / "s.wav"))
    monkeypatch.setattr(batch_parent, "start_watchdog", lambda stop: None)
    load_child_config(monkeypatch, presets.write_overlay(tmp_path, {}, {}))
    assert preset_render.main([str(tmp_path / "s.wav"), str(tmp_path), "cathar", str(strategy), ""]) == 0
    assert seen == [None]


def test_preset_render_usage():
    assert preset_render.main([]) == 2


def _presets_on(monkeypatch, tmp_path, fail=(), missing=()):
    monkeypatch.setenv(presets.STAGE_CACHE_ENV, str(tmp_path / "cache"))
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_CANDIDATES", ["apl_v10", "cathar_bias4"])
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_PRESET_MIN_S", 0.0)
    monkeypatch.setattr(two_pass, "_engine_available", lambda engine: engine not in missing)

    def fake_child(source, preset_dir, _engine, strategy, overlay_path, stage_cache):
        assert overlay_path == Path(preset_dir) / presets.OVERLAY_NAME
        assert stage_cache.name == "stage_cache"
        name = Path(preset_dir).name.removeprefix("preset_")
        if name in fail:
            raise RuntimeError("child died")
        assert (Path(preset_dir) / presets.OVERLAY_NAME).is_file()
        assert strategy["mode"]
        out = Path(preset_dir) / f"{name}.wav"
        data, rate = sf.read(str(source))
        sf.write(str(out), data, rate, subtype="FLOAT")
        return out

    monkeypatch.setattr(presets, "run_child", fake_child)


def test_gate_can_choose_a_preset(tmp_path, monkeypatch):
    _presets_on(monkeypatch, tmp_path)
    _restored, groups = _incumbent_run(tmp_path, monkeypatch, {"incumbent": 2.0, "auto_pure_linear": 2.0, "apl_v10": 0.2})
    assert [group["engine"] for group in groups] == ["apl_v10", "apl_v10"]


def test_a_failed_or_unavailable_preset_is_left_out(tmp_path, monkeypatch, capsys):
    _presets_on(monkeypatch, tmp_path, fail=("apl_v10",), missing=("cathar",))
    _restored, groups = _incumbent_run(tmp_path, monkeypatch, {"incumbent": 2.0, "auto_pure_linear": 0.2, "apl_v10": 0.1})
    assert [group["engine"] for group in groups] == ["auto_pure_linear", "auto_pure_linear"]
    out = capsys.readouterr().out
    assert "preset apl_v10 failed" in out
    assert "not installed" in out


def test_no_candidates_runs_no_child(tmp_path, monkeypatch):
    monkeypatch.setattr(presets, "run_child", lambda *a: pytest.fail("child ran"))
    _restored, groups = _incumbent_run(tmp_path, monkeypatch, {"incumbent": 2.0, "auto_pure_linear": 0.2})
    assert [group["engine"] for group in groups] == ["auto_pure_linear", "auto_pure_linear"]
    assert not list((tmp_path / "two_pass").glob("group_*/preset_*"))


def test_preset_keys_leave_the_render_digest_alone(monkeypatch):
    before = two_pass.config_digest()
    monkeypatch.setitem(two_pass.cfg.CONFIG, "two_pass_candidates", ["apl_v10"])
    assert two_pass.config_digest() == before


def test_engine_available_reads_the_scanner(monkeypatch):
    from modules import auto_scanner

    monkeypatch.setattr(auto_scanner, "_cathar_available", lambda: False)
    monkeypatch.setattr(auto_scanner, "_neural_denoiser_available", lambda: True)
    assert not two_pass._engine_available("cathar")
    assert two_pass._engine_available("auto_pure_linear")


def test_a_preset_failing_in_preparation_is_left_out(tmp_path, monkeypatch, capsys):
    _presets_on(monkeypatch, tmp_path)

    def broken(*_a):
        raise OSError("disk full")

    monkeypatch.setattr(presets, "write_overlay", broken)
    _restored, groups = _incumbent_run(tmp_path, monkeypatch, {"incumbent": 2.0, "auto_pure_linear": 0.2, "apl_v10": 0.1})
    assert [group["engine"] for group in groups] == ["auto_pure_linear", "auto_pure_linear"]
    assert "disk full" in capsys.readouterr().out


def test_a_frozen_build_skips_the_presets(tmp_path, monkeypatch, capsys):
    _presets_on(monkeypatch, tmp_path)
    monkeypatch.setattr(two_pass.sys, "frozen", True, raising=False)
    monkeypatch.setattr(presets, "run_child", lambda *a: pytest.fail("child ran"))
    _restored, groups = _incumbent_run(tmp_path, monkeypatch, {"incumbent": 2.0, "auto_pure_linear": 0.2, "apl_v10": 0.1})
    assert [group["engine"] for group in groups] == ["auto_pure_linear", "auto_pure_linear"]
    assert capsys.readouterr().out.count("skipped in this build") == 2


def test_a_group_shorter_than_the_judge_window_renders_no_preset(tmp_path, monkeypatch, capsys):
    _presets_on(monkeypatch, tmp_path)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_PRESET_MIN_S", 15.0)
    monkeypatch.setattr(presets, "run_child", lambda *a: pytest.fail("child ran"))
    _restored, groups = _incumbent_run(tmp_path, monkeypatch, {"incumbent": 2.0, "auto_pure_linear": 0.2, "apl_v10": 0.1})
    assert [group["engine"] for group in groups] == ["auto_pure_linear", "auto_pure_linear"]
    assert capsys.readouterr().out.count("judged span") == 2


def test_preset_judged_seconds_counts_the_padded_pieces():
    group = two_pass.Group(("k",), [], pieces=[(0, 300, 0), (1000, 1600, 300)])
    assert two_pass.preset_judged_seconds(group, 100) == 9.0
    assert config.TWO_PASS_PRESET_MIN_S == 15.0
