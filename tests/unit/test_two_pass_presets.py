"""Two-pass setting presets: config parsing, the overlay, the child entry point and the gate's choice among them."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import soundfile as sf
import yaml

from modules import config, preset_render, two_pass
from modules import two_pass_presets as presets
from tests.unit.test_two_pass_incumbent import _incumbent_run

KNOWN = {"pause_floor_fill_db", "cathar_alpha", "two_pass_enable"}


def test_shipped_presets_are_defined_but_not_enabled():
    assert config.CONFIG["two_pass_candidates"] == []
    assert config.TWO_PASS_CANDIDATES == []
    assert set(config.TWO_PASS_PRESETS) == {"apl_v10", "cathar_final", "cathar_bias4"}
    assert config.TWO_PASS_PRESETS["cathar_bias4"] == {"engine": "cathar", "overrides": {"cathar_suppress_noise_bias": 4.0}}


def test_shipped_overrides_are_known_keys():
    defaults, _source = config.load_config()
    for preset in presets.DEFAULT_PRESETS.values():
        assert set(preset["overrides"]) <= set(defaults)


def test_unknown_and_protected_overlay_keys_are_rejected_with_a_warning(capsys):
    raw = {"p": {"engine": "cathar", "overrides": {"cathar_alpha": 1.5, "cathar_alfa": 2, "two_pass_enable": True}}}
    assert presets.normalize_presets(raw, KNOWN) == {"p": {"engine": "cathar", "overrides": {"cathar_alpha": 1.5}}}
    out = capsys.readouterr().out
    assert "cathar_alfa" in out and "two_pass_enable" in out


@pytest.mark.parametrize(
    "raw",
    [{"auto_pure_linear": {"engine": "cathar"}}, {"bad name": {"engine": "cathar"}}, {"p": "x"}, {"p": {"engine": "hybrid"}}],
)
def test_invalid_presets_are_dropped(raw, capsys):
    assert not presets.normalize_presets(raw, KNOWN)
    assert "[Warning]" in capsys.readouterr().out


def test_preset_table_falls_back_to_the_shipped_one():
    assert presets.normalize_presets(None, KNOWN) == presets.DEFAULT_PRESETS
    assert presets.normalize_presets(["x"], KNOWN) == presets.DEFAULT_PRESETS


@pytest.mark.parametrize(
    "raw, want",
    [(None, []), ("apl_v10", []), (5, []), (["apl_v10", "nope", "apl_v10", "cathar_final"], ["apl_v10", "cathar_final"])],
)
def test_candidates_are_validated(raw, want):
    assert presets.normalize_candidates(raw, presets.DEFAULT_PRESETS) == want


def test_user_config_is_normalised(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text("two_pass_candidates: [cathar_bias4, ghost]\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    defaults, source = config.load_config()
    assert source == "config.yaml"
    assert defaults["two_pass_candidates"] == ["cathar_bias4"]


def test_overlay_writer_adds_overrides_and_turns_two_pass_off(tmp_path):
    path = presets.write_overlay(tmp_path, {"cathar_alpha": 1.0, "two_pass_enable": True, "extensions": [".mp4"]}, {"cathar_alpha": 1.5})
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert data == {"cathar_alpha": 1.5, "two_pass_enable": False, "two_pass_candidates": [], "extensions": [".mp4"]}


def test_overlay_is_the_config_a_child_reads(tmp_path):
    presets.write_overlay(tmp_path, config.CONFIG, {"cathar_alpha": 1.5})
    code = "from modules import config; print(config.CONFIG['cathar_alpha'], config.TWO_PASS_ENABLE)"
    env = {**os.environ, "PYTHONPATH": str(presets.repo_root())}
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True, check=True).stdout
    assert out.split() == ["1.5", "False"]


def test_seed_copies_the_group_engine_folder_once(tmp_path):
    (tmp_path / "cathar").mkdir()
    (tmp_path / "cathar" / "step.json").write_text("a", encoding="utf-8")
    preset_dir = tmp_path / "preset_x"
    preset_dir.mkdir()
    presets.seed_from(tmp_path, preset_dir, "cathar")
    (tmp_path / "cathar" / "step.json").write_text("b", encoding="utf-8")
    presets.seed_from(tmp_path, preset_dir, "cathar")
    assert (preset_dir / "cathar" / "step.json").read_text(encoding="utf-8") == "a"


def test_stage_cache_is_kept_or_named(tmp_path, monkeypatch):
    monkeypatch.setenv(presets.STAGE_CACHE_ENV, "C:/given")
    assert presets.ensure_stage_cache(tmp_path) == "C:/given"
    monkeypatch.delenv(presets.STAGE_CACHE_ENV)
    named = presets.ensure_stage_cache(tmp_path)
    assert Path(named).is_absolute() and os.environ[presets.STAGE_CACHE_ENV] == named


def test_child_command_and_env(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "elsewhere")
    cmd = presets.child_command(tmp_path / "s.wav", tmp_path, "cathar", None)
    assert cmd[1:3] == ["-m", "modules.preset_render"] and cmd[-1] == "" and cmd[-3] == "cathar"
    assert presets.child_command(tmp_path / "s.wav", tmp_path, "cathar", 2)[-1] == "2.0"
    env = presets.child_env()
    assert env["PYTHONPATH"].split(os.pathsep) == [str(presets.repo_root()), "elsewhere"]
    assert str(os.getpid()) in env["AI_RESTORE_BATCH_PARENT"]


def _record(folder, wav):
    (Path(folder) / presets.RESULT_NAME).write_text(str(wav), encoding="utf-8")


def test_run_child_runs_in_the_preset_folder_and_reads_its_result(tmp_path, monkeypatch):
    from modules import utils

    wav = tmp_path / "out.wav"
    wav.write_bytes(b"x")
    seen = {}

    def fake(cmd, env=None, description=None, cwd=None):
        seen.update(cmd=cmd, cwd=cwd, description=description, env=env)
        _record(cwd, wav)

    monkeypatch.setattr(utils, "run_command_with_progress", fake)
    assert presets.run_child(tmp_path / "s.wav", tmp_path, "cathar", {"mode": "cathar"}) == wav
    assert seen["cwd"] == tmp_path
    assert json.loads((tmp_path / presets.STRATEGY_NAME).read_text(encoding="utf-8")) == {"mode": "cathar"}
    monkeypatch.setattr(utils, "run_command_with_progress", lambda *a, **k: pytest.fail("reran"))
    assert presets.run_child(tmp_path / "s.wav", tmp_path, "cathar", {}) == wav


def test_run_child_raises_on_failure_or_no_output(tmp_path, monkeypatch):
    from modules import utils

    def boom(*_a, **_k):
        raise subprocess.CalledProcessError(1, ["x"])

    monkeypatch.setattr(utils, "run_command_with_progress", boom)
    with pytest.raises(RuntimeError, match="failed"):
        presets.run_child(tmp_path / "s.wav", tmp_path, "cathar", {})
    monkeypatch.setattr(utils, "run_command_with_progress", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="no output"):
        presets.run_child(tmp_path / "s.wav", tmp_path, "cathar", {})


def test_preset_render_entry_point(tmp_path, monkeypatch):
    from modules import batch_parent

    strategy = tmp_path / "strategy.json"
    strategy.write_text(json.dumps({"mode": "cathar"}), encoding="utf-8")
    calls = {}

    def fake_render(source, folder, engine, strat, duration):
        calls.update(args=(source, folder, engine, strat, duration))
        out = folder / "r.wav"
        out.write_bytes(b"x")
        return out

    monkeypatch.setattr(two_pass, "render", fake_render)
    monkeypatch.setattr(batch_parent, "start_watchdog", lambda: calls.update(watched=True))
    monkeypatch.setenv("AI_RESTORE_EVENT_LOG", str(tmp_path))
    assert preset_render.main([str(tmp_path / "s.wav"), str(tmp_path), "cathar", str(strategy), "3.5"]) == 0
    assert calls["args"][2:] == ("cathar", {"mode": "cathar"}, 3.5) and calls["watched"]
    assert "AI_RESTORE_EVENT_LOG" not in os.environ
    assert presets.read_result(tmp_path) == (tmp_path / "r.wav").resolve()


def test_preset_render_without_a_duration(tmp_path, monkeypatch):
    from modules import batch_parent

    strategy = tmp_path / "strategy.json"
    strategy.write_text("{}", encoding="utf-8")
    seen = []
    monkeypatch.setattr(two_pass, "render", lambda s, folder, e, st, duration: seen.append(duration) or (folder / "s.wav"))
    monkeypatch.setattr(batch_parent, "start_watchdog", lambda: None)
    assert preset_render.main([str(tmp_path / "s.wav"), str(tmp_path), "cathar", str(strategy), ""]) == 0
    assert seen == [None]


def test_preset_render_usage():
    assert preset_render.main([]) == 2


def _presets_on(monkeypatch, tmp_path, fail=(), missing=()):
    monkeypatch.setenv(presets.STAGE_CACHE_ENV, str(tmp_path / "cache"))
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_CANDIDATES", ["apl_v10", "cathar_bias4"])
    monkeypatch.setattr(two_pass, "_engine_available", lambda engine: engine not in missing)

    def fake_child(source, preset_dir, engine, strategy):
        name = Path(preset_dir).name.removeprefix("preset_")
        if name in fail:
            raise RuntimeError("child died")
        assert (Path(preset_dir) / presets.OVERLAY_NAME).is_file() and strategy["mode"]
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
    assert "preset apl_v10 failed" in out and "not installed" in out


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
