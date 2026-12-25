"""Shared fakes for the pass 2 parallel-schedule tests."""

from pathlib import Path

import numpy as np
import soundfile as sf

from modules import processing, ram_reservations, two_pass, two_pass_concurrency, two_pass_parallel
from modules import two_pass_switch as switch
from modules.ear import judge
from modules.vhs_segments import Segmentation
from tests.unit.test_two_pass import RATE, _scene, _wav
from tests.unit.two_pass_fakes import install_fakes

APL, CATHAR = "auto_pure_linear", "cathar"
SCALE = {APL: 0.9, CATHAR: 0.5}
DISTANCE = {"incumbent": 0.2, APL: 2.0, CATHAR: 2.0}


def verdict(_source, render, _tape=None):
    """A fake ear verdict keyed by the render's file stem."""
    value = DISTANCE.get(Path(render).stem, 3.0)
    return judge.Verdict({"hiss_prog_excess_db.output.median": value}, [], value, 0.1)


def tape(tmp_path, monkeypatch, engine=APL):
    """An 8 s two-scene tape with stub engines and the region candidates on."""
    original = _wav(tmp_path / "o.wav", 0.1 * np.sin(np.arange(8 * RATE) / 5.0) + 0.01)
    scenes = [_scene(0, 4 * RATE, 0), _scene(4 * RATE, 8 * RATE, 1)]
    monkeypatch.setattr(two_pass, "_segmentation", lambda *_a: Segmentation(RATE, scenes, []))
    monkeypatch.setattr(two_pass, "_scan", lambda _s, _e: {"mode": engine, "sync_method": "shift"})
    install_fakes(monkeypatch, SCALE, DISTANCE)
    monkeypatch.setattr(judge, "judge", verdict)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_ENGINE_EAR_PICK", False)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_CONCURRENT_CATHAR", False)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_REGION_SELECT", True)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_REGION_CANDIDATES", [APL, CATHAR])
    monkeypatch.setattr(switch.cfg, "TWO_PASS_REGION_SELECT", True)
    monkeypatch.setattr(switch.cfg, "TWO_PASS_REGION_CANDIDATES", [APL, CATHAR])
    monkeypatch.setattr(ram_reservations, "budget_gb", lambda: 64.0)
    monkeypatch.setattr(ram_reservations, "headroom_gb", lambda: (64.0, 64.0))
    monkeypatch.setattr(two_pass_concurrency, "ram_fits", lambda _need: True)
    monkeypatch.setattr(two_pass_concurrency, "runs_beside", lambda *_a: True)
    monkeypatch.setattr(two_pass_parallel, "_vram_fits", lambda _jobs: True)
    monkeypatch.setattr(processing, "_align_stems", lambda ref, src, dst, **kw: Path(dst).write_bytes(b"x") or src)
    monkeypatch.setattr(processing, "_final_mux_single_audio_step", lambda *a, **kw: None)
    return original


def samples(path):
    """The decoded float samples of `path`."""
    return sf.read(str(path), dtype="float32")[0]


def run_tape(tmp_path, monkeypatch, parallel, engine=APL):
    """One stub two-pass run; returns `tmp_path`."""
    tmp_path.mkdir()
    original = tape(tmp_path, monkeypatch, engine)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_PARALLEL", parallel)
    monkeypatch.setattr(two_pass_parallel.cfg, "TWO_PASS_PARALLEL", parallel)
    assert two_pass.run("auto", tmp_path, original, tmp_path / "v.mkv", tmp_path / "out.mkv", 8.0) is True
    return tmp_path


def region_wavs(root):
    """`{relative path: samples}` of every region candidate WAV under `root`."""
    found = {}
    for path in sorted((root / "two_pass").glob("region_*/*.wav")):
        found[path.relative_to(root).as_posix()] = samples(path)
    return found


def run_default(tmp_path, monkeypatch, parallel):
    """A stub run with region candidates off and concurrent cathar on."""
    tmp_path.mkdir()
    original = tape(tmp_path, monkeypatch)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_REGION_SELECT", False)
    monkeypatch.setattr(switch.cfg, "TWO_PASS_REGION_SELECT", False)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_CONCURRENT_CATHAR", True)
    monkeypatch.setattr(two_pass_concurrency.cfg, "TWO_PASS_CONCURRENT_CATHAR", True)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_PARALLEL", parallel)
    monkeypatch.setattr(two_pass_parallel.cfg, "TWO_PASS_PARALLEL", parallel)
    assert two_pass.run("auto", tmp_path, original, tmp_path / "v.mkv", tmp_path / "out.mkv", 8.0) is True
    return tmp_path


def group_wavs(root):
    """`{relative path: samples}` of every group WAV under `root`."""
    found = {}
    for path in sorted((root / "two_pass").glob("group_*/*.wav")):
        found[path.relative_to(root).as_posix()] = samples(path)
    return found
