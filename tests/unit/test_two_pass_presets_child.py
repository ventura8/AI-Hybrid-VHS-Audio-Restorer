"""Two-pass presets on the child's side: the cathar seed, the child's environment, the overlay and the strategy file."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import yaml

from modules import config
from modules import two_pass_presets as presets
from modules.two_pass_reuse import write_marker


def _step(folder, name, command):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.wav").write_bytes(b"wav")
    (folder / f"{name}.json").write_text(json.dumps({"command": command, "input_sha256": "0"}), encoding="utf-8")


def test_seed_copies_only_the_sidecar_keyed_cathar_steps_once(tmp_path):
    own = tmp_path / "cathar"
    _step(own, "declick", ["declick"])
    _step(own / "restore", "denoise", ["denoise"])
    (own / "restore" / "reference_suppressed.wav").write_bytes(b"stale")
    (own / "restore" / "polished_x.wav").write_bytes(b"stale")
    (own / "restore" / "notes.json").write_text("{}", encoding="utf-8")
    (own / "lonely.json").write_text(json.dumps({"command": [], "input_sha256": "0"}), encoding="utf-8")
    (own / "broken.json").write_text("{", encoding="utf-8")
    write_marker(own, "d", True)
    preset_dir = tmp_path / "preset_x"
    preset_dir.mkdir()
    presets.seed_from(tmp_path, preset_dir, "cathar")
    seeded = sorted(path.relative_to(preset_dir).as_posix() for path in preset_dir.rglob("*") if path.is_file())
    assert seeded == [
        "cathar/declick.json",
        "cathar/declick.wav",
        "cathar/restore/denoise.json",
        "cathar/restore/denoise.wav",
        "cathar/seed_marker.json",
    ]
    (own / "declick.wav").write_bytes(b"new")
    presets.seed_from(tmp_path, preset_dir, "cathar")
    assert (preset_dir / "cathar" / "declick.wav").read_bytes() == b"wav"


def test_a_degraded_or_unmarked_group_render_is_never_seeded(tmp_path):
    _step(tmp_path / "cathar", "declick", ["declick"])
    presets.seed_from(tmp_path, tmp_path / "p", "cathar")
    assert not (tmp_path / "p").exists()
    write_marker(tmp_path / "cathar", "d", False)
    presets.seed_from(tmp_path, tmp_path / "p", "cathar")
    assert not (tmp_path / "p").exists()


def test_seed_without_a_group_render_copies_nothing(tmp_path):
    presets.seed_from(tmp_path, tmp_path / "p", "cathar")
    assert not (tmp_path / "p").exists()


def test_an_apl_preset_is_never_seeded(tmp_path):
    _step(tmp_path / "auto_pure_linear", "decrackle", ["decrackle"])
    presets.seed_from(tmp_path, tmp_path / "p", "auto_pure_linear")
    assert not (tmp_path / "p").exists()


def test_child_command_and_env_leave_the_parent_environment_alone(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "elsewhere")
    monkeypatch.delenv(presets.STAGE_CACHE_ENV, raising=False)
    cmd = presets.child_command(tmp_path / "s.wav", tmp_path, "cathar", None)
    assert cmd[1:3] == ["-m", "modules.preset_render"]
    assert cmd[-1] == ""
    assert cmd[-3] == "cathar"
    assert presets.child_command(tmp_path / "s.wav", tmp_path, "cathar", 2)[-1] == "2.0"
    env = presets.child_env(tmp_path / "config.yaml", tmp_path / "cache")
    assert env["PYTHONPATH"].split(os.pathsep) == [str(presets.repo_root()), "elsewhere"]
    assert str(os.getpid()) in env["AI_RESTORE_BATCH_PARENT"]


def test_child_env_names_the_overlay_and_a_stage_cache_without_touching_the_parent(tmp_path, monkeypatch):
    monkeypatch.delenv(presets.STAGE_CACHE_ENV, raising=False)
    env = presets.child_env(tmp_path / "config.yaml", tmp_path / "cache")
    assert env[config.CONFIG_ENV] == str((tmp_path / "config.yaml").resolve())
    assert env[presets.STAGE_CACHE_ENV] == str((tmp_path / "cache").resolve())
    assert presets.STAGE_CACHE_ENV not in os.environ
    monkeypatch.setenv(presets.STAGE_CACHE_ENV, "given")
    assert presets.STAGE_CACHE_ENV not in presets.child_env(tmp_path / "config.yaml", tmp_path / "cache")


def test_config_env_names_the_first_config_path(tmp_path, monkeypatch):
    monkeypatch.setenv(config.CONFIG_ENV, str(tmp_path / "o.yaml"))
    assert config._config_paths()[0] == tmp_path / "o.yaml"
    monkeypatch.delenv(config.CONFIG_ENV)
    assert len(config._config_paths()) == 2


def test_overlay_coerces_tuples_paths_and_numpy(tmp_path):
    raw = {"a": (1, 2), "b": Path("x/y"), "c": np.float32(1.5), "d": np.arange(2), "e": {"f": {3}}}
    data = yaml.safe_load(presets.write_overlay(tmp_path, raw, {}).read_text(encoding="utf-8"))
    assert data["a"] == [1, 2]
    assert data["b"] == str(Path("x/y"))
    assert data["c"] == 1.5
    assert data["d"] == [0, 1]
    assert data["e"] == {"f": [3]}


def test_strategy_round_trip_keeps_types(tmp_path):
    strategy = {"t": (1, (2.0, "x")), "p": Path("a/b"), "n": np.float64(0.5), "i": np.int32(3), "arr": np.arange(3), 4: [None, True]}
    presets.dump_strategy(strategy, tmp_path / "s.json")
    back = presets.load_strategy(tmp_path / "s.json")
    assert back["t"] == (1, (2.0, "x"))
    assert back["p"] == Path("a/b")
    assert back[4] == [None, True]
    assert isinstance(back["n"], np.float64)
    assert back["n"] == pytest.approx(0.5)
    assert back["i"].dtype == np.int32
    assert isinstance(back["arr"], np.ndarray)
    assert back["arr"].tolist() == [0, 1, 2]


def test_two_preset_children_share_a_stage_cache_key_environment(tmp_path):
    from modules import stage_cache_key

    first = {**presets.child_env(tmp_path / "preset_a" / "config.yaml", tmp_path / "cache"), "AI_RESTORE_LISTENER": "user"}
    second = {**presets.child_env(tmp_path / "preset_b" / "config.yaml", tmp_path / "cache"), "AI_RESTORE_LISTENER": "user"}
    second["AI_RESTORE_BATCH_PARENT"] = "1:2"
    assert stage_cache_key.keyed_environment(first) == stage_cache_key.keyed_environment(second) == {"AI_RESTORE_LISTENER": "user"}


def test_child_timeout_reads_the_length_or_falls_back(tmp_path):
    import soundfile as sf

    wav = tmp_path / "a.wav"
    sf.write(str(wav), np.zeros(4410, dtype=np.float32), 44100)
    assert presets.child_timeout(wav) == pytest.approx(presets.CHILD_TIMEOUT_BASE_S + 2.0)
    assert presets.child_timeout(tmp_path / "missing.wav") == pytest.approx(presets.CHILD_TIMEOUT_BASE_S)
    (tmp_path / "junk.wav").write_bytes(b"not audio")
    assert presets.child_timeout(tmp_path / "junk.wav") == pytest.approx(presets.CHILD_TIMEOUT_BASE_S)
