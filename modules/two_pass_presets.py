"""Named setting presets two-pass renders for each group beside the engines (`two_pass_candidates`).

The modules read their settings by value at import (`from .config import X`), so a preset cannot be applied inside
the running process. A preset's group render runs in a child interpreter instead (`modules.preset_render`), started
in the preset's own folder, where an overlay `config.yaml` (the active configuration, the preset's overrides, two-pass
off) is the configuration the child reads (`config._config_paths` reads the launch directory first).

The children run one at a time: the batch sizing charges one process per file, and a neural child needs about 6 GB
of VRAM. A cathar preset's folder is seeded with the group's own cathar render, so cathar's step cache (a sidecar per
step keyed on the command and the input) re-runs only the steps the overrides change; an APL child shares the stage
cache (`AI_RESTORE_STAGE_CACHE`, set for the parent too) and replays the neural output wherever its key matches.

`two_pass_candidates: []` (the default) runs no child, so every output keeps its bytes. The shipped presets are off
until the AI ear confirms them.
"""

import json
import os
import re
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path

ENGINES = ("auto_pure_linear", "cathar")
# Keys an overlay may not set: the overlay turns two-pass off itself and runs no presets of its own.
PROTECTED_KEYS = ("two_pass_enable", "two_pass_candidates", "two_pass_presets")
# Names that would collide with a group's render keys (the engines, the incumbent).
RESERVED_NAMES = ENGINES + ("incumbent", "auto")
_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
DEFAULT_PRESETS = {
    "apl_v10": {
        "engine": "auto_pure_linear",
        "overrides": {
            "pause_floor_fill_db": 24.0,
            "pause_floor_hf_cut_db": 18.0,
            "linear_air_gain_db": 0.0,
            "apl_suppress_noise_bias": 2.0,
        },
    },
    "cathar_final": {"engine": "cathar", "overrides": {"cathar_alpha": 1.5, "cathar_split_band_hz": 4000.0}},
    "cathar_bias4": {"engine": "cathar", "overrides": {"cathar_suppress_noise_bias": 4.0}},
}
OVERLAY_NAME = "config.yaml"
STRATEGY_NAME = "strategy.json"
RESULT_NAME = "rendered.txt"
STAGE_CACHE_ENV = "AI_RESTORE_STAGE_CACHE"
EVENT_LOG_ENV = "AI_RESTORE_EVENT_LOG"


def default_presets():
    """A fresh copy of the shipped preset table."""
    return json.loads(json.dumps(DEFAULT_PRESETS))


def _warn(message):
    print(f"[Warning] {message}")


def _valid_name(name):
    return isinstance(name, str) and bool(_NAME.match(name)) and name not in RESERVED_NAMES


def _known_overrides(name, overrides, known):
    """The overrides whose key the configuration knows and an overlay may set; each other one is warned about."""
    kept = {}
    for key, value in overrides.items():
        if key in known and key not in PROTECTED_KEYS:
            kept[key] = value
        else:
            _warn(f"two_pass_presets.{name}: unknown or protected key {key!r} ignored.")
    return kept


def _valid_spec(name, spec):
    """Whether `spec` is a usable preset: a folder-safe name, a known engine, overrides as a mapping."""
    return (
        _valid_name(name)
        and isinstance(spec, Mapping)
        and spec.get("engine") in ENGINES
        and isinstance(spec.get("overrides") or {}, Mapping)
    )


def _preset(name, spec, known):
    """`{"engine", "overrides"}` for a valid preset, else None with a warning."""
    if not _valid_spec(name, spec):
        _warn(f"two_pass_presets: invalid preset {name!r} (engine one of {ENGINES}, overrides a mapping) ignored.")
        return None
    return {"engine": spec["engine"], "overrides": _known_overrides(name, spec.get("overrides") or {}, known)}


def normalize_presets(raw, known):
    """The preset table: the shipped one when unset or invalid, invalid entries dropped with a warning."""
    if not isinstance(raw, Mapping):
        if raw is not None:
            _warn(f"Invalid two_pass_presets={raw!r}; falling back to the shipped presets.")
        return default_presets()
    return _valid_presets(raw, known)


def _valid_presets(raw, known):
    """The valid entries of the table `raw`."""
    presets = {name: _preset(name, spec, known) for name, spec in raw.items()}
    return {name: preset for name, preset in presets.items() if preset is not None}


def normalize_candidates(raw, presets):
    """The enabled preset names, in order, each once; a name the table lacks is dropped with a warning."""
    if raw is None:
        return []
    if isinstance(raw, str) or not isinstance(raw, (list, tuple)):
        _warn(f"Invalid two_pass_candidates={raw!r}; no presets run.")
        return []
    return _known_names(raw, presets)


def _known_names(raw, presets):
    names = []
    for name in raw:
        if name not in presets:
            _warn(f"two_pass_candidates: unknown preset {name!r} ignored.")
        elif name not in names:
            names.append(name)
    return names


def normalize(defaults, known):
    """Normalises `two_pass_presets` and `two_pass_candidates` in `defaults` against the `known` keys."""
    defaults["two_pass_presets"] = normalize_presets(defaults.get("two_pass_presets"), known)
    defaults["two_pass_candidates"] = normalize_candidates(defaults.get("two_pass_candidates"), defaults["two_pass_presets"])


def overlay(config, overrides):
    """The child's configuration: `config` with `overrides`, two-pass off and no presets of its own."""
    data = dict(config)
    data.update(overrides)
    data.update({"two_pass_enable": False, "two_pass_candidates": []})
    return data


def write_overlay(folder, config, overrides):
    """Writes the overlay configuration into `folder/config.yaml`; returns its path."""
    import yaml

    path = Path(folder) / OVERLAY_NAME
    path.write_text(yaml.safe_dump(overlay(config, overrides), sort_keys=True, allow_unicode=True), encoding="utf-8")
    return path


def seed_from(group_dir, preset_dir, engine):
    """Copies the group's own `engine` render folder into the preset's, once, so cathar's step cache can skip."""
    own, seeded = Path(group_dir) / engine, Path(preset_dir) / engine
    if own.is_dir() and not seeded.exists():
        shutil.copytree(own, seeded)


def ensure_stage_cache(work_folder):
    """Names a stage cache for the parent and its children when none is set; returns the one in force."""
    current = os.environ.get(STAGE_CACHE_ENV, "").strip()
    if not current:
        current = str((Path(work_folder) / "stage_cache").resolve())
        os.environ[STAGE_CACHE_ENV] = current
    return current


def repo_root():
    """The folder holding the `modules` package, for the child's `-m modules.preset_render`."""
    return Path(__file__).resolve().parent.parent


def child_command(source, preset_dir, engine, duration):
    """The child's command line."""
    return [
        sys.executable,
        "-m",
        "modules.preset_render",
        str(Path(source).resolve()),
        str(Path(preset_dir).resolve()),
        engine,
        str(Path(preset_dir).resolve() / STRATEGY_NAME),
        "" if duration is None else repr(float(duration)),
    ]


def child_env():
    """The child's environment additions: this process as its parent, the repository on its path."""
    from . import batch_parent

    paths = [str(repo_root())] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    return {batch_parent.PARENT_ENV: batch_parent.token(), "PYTHONPATH": os.pathsep.join(paths)}


def read_result(preset_dir):
    """The restored WAV the child recorded, or None when there is none."""
    path = Path(preset_dir) / RESULT_NAME
    if not path.is_file():
        return None
    wav = Path(path.read_text(encoding="utf-8").strip())
    return wav if wav.is_file() else None


def run_child(source, preset_dir, engine, strategy, duration=None):
    """Renders `source` with `engine` in a child started in `preset_dir`; returns the restored WAV.

    Raises RuntimeError when the child fails or records no output. A recorded output from an earlier run is reused.
    """
    from .utils import run_command_with_progress

    done = read_result(preset_dir)
    if done is not None:
        return done
    (Path(preset_dir) / STRATEGY_NAME).write_text(json.dumps(strategy, default=str), encoding="utf-8")
    try:
        run_command_with_progress(
            child_command(source, preset_dir, engine, duration), env=child_env(), description="Two-pass preset", cwd=preset_dir
        )
    except Exception as exc:
        raise RuntimeError(f"preset render in {preset_dir} failed: {exc}") from exc
    wav = read_result(preset_dir)
    if wav is None:
        raise RuntimeError(f"preset render in {preset_dir} recorded no output")
    return wav
