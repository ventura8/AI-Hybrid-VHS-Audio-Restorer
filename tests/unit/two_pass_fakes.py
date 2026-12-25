"""Shared fake renders for the two-pass tests: each candidate is the group source scaled by its own factor, and the
ear's distance is looked up by the render's file stem."""

import importlib
import sys
from pathlib import Path

import soundfile as sf
import yaml

import modules
from modules import config, two_pass
from modules import two_pass_presets as presets
from modules.ear import judge
from tests.unit.test_two_pass import _wav


def load_child_config(monkeypatch, overlay):
    """Import the child's config after the parent has set its environment, leaving the parent's bindings intact."""
    monkeypatch.setenv(config.CONFIG_ENV, str(overlay))
    monkeypatch.delattr(modules, "config")
    monkeypatch.delitem(sys.modules, config.__name__)
    return importlib.import_module(config.__name__)


def scaled(source, out, scale):
    """`source` times `scale`, written to `out`."""
    data, rate = sf.read(str(source))
    return _wav(out, data * scale, rate)


def install_fakes(monkeypatch, scale, distance, seen=None):
    """Patches the engine render, the preset child and the ear; a preset's overlay is recorded in `seen` when given."""

    def fake_render(source, folder, engine, strategy, duration=None):
        del strategy, duration
        Path(folder).mkdir(parents=True, exist_ok=True)
        return scaled(source, Path(folder) / f"{engine}.wav", scale[engine])

    def fake_child(source, preset_dir, engine, strategy, overlay_path, stage_cache=None, duration=None):
        del engine, strategy, stage_cache, duration
        name = Path(preset_dir).name.removeprefix("preset_")
        if seen is not None:
            seen.setdefault("overlays", {})[name] = yaml.safe_load(Path(overlay_path).read_text(encoding="utf-8"))
        return scaled(source, Path(preset_dir) / f"{name}.wav", scale[name])

    def verdict(_source, render, _tape=None):
        # The blended whole tape (`two_pass_whole_gate.settle`) reads clean.
        value = 0.0 if Path(render).stem == "whole_blend" else distance[Path(render).stem]
        return judge.Verdict({"hiss_prog_excess_db.output.median": value}, [], value, 0.1)

    monkeypatch.setattr(two_pass, "render", fake_render)
    monkeypatch.setattr(two_pass, "_engine_available", lambda engine: True)
    monkeypatch.setattr(presets, "run_child", fake_child)
    monkeypatch.setattr(judge, "judge", verdict)
