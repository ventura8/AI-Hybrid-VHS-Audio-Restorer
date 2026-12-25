"""Named setting presets two-pass renders for each group beside the engines (`two_pass_candidates`).

The modules read their settings by value at import (`from .config import X`), so a preset cannot be applied inside
the running process. A preset's group render runs in a child interpreter instead (`modules.preset_render`), started
with the parent's working directory (relative paths in the settings resolve as the parent's do) and `AI_RESTORE_CONFIG`
naming an overlay `config.yaml` in the preset's folder: the active configuration, the preset's overrides, two-pass off.

The children run one at a time: the batch sizing charges one process per file, and a neural child needs about 6 GB
of VRAM. A cathar preset's folder is seeded with the group's cathar CLI step outputs and their sidecars (keyed on the
command and the input), so cathar re-runs only the steps the overrides change; the Python stages after it are never
seeded. APL children share a stage cache (`AI_RESTORE_STAGE_CACHE`, set in the children's environment only).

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

import numpy as np

APL, CATHAR = "auto_pure_linear", "cathar"
ENGINES = (APL, CATHAR)
# The shipped `two_pass_region_candidates`: the default and what a blank or invalid value falls back to.
# Planned versions made from the finished safe version instead of a render of their own (`modules/planned_hiss.py`):
# names a candidate list knows without a preset.
DERIVED_CANDIDATES = ("planned_hiss_light", "planned_hiss", "planned_hiss_deep")
REGION_CANDIDATES = (*DERIVED_CANDIDATES, "planned_apl", "planned_cathar")
GATE_KEYS = ("two_pass_gate_strict", "two_pass_gate_defects")
# What a v1.5.1 configuration cannot name and must keep off to decide as v1.5.1 did.
OLDER_OFF = (*GATE_KEYS, "two_pass_gate_tape_context")
# Keys an overlay may not set: the overlay turns two-pass off itself and runs no presets of its own.
PROTECTED_KEYS = ("two_pass_enable", "two_pass_candidates", "two_pass_presets")
# Names that would collide with a group's render keys (the engines, the incumbent).
RESERVED_NAMES = ENGINES + ("incumbent", "auto") + DERIVED_CANDIDATES
_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
ENGINE_KEY, OVERRIDES_KEY, FILL_KEY = "engine", "overrides", "pause_floor_fill_db"
_WINDOWS_DEVICES = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}


def _row(engine, overrides):
    """A preset table row: `engine` with `overrides`."""
    return {ENGINE_KEY: engine, OVERRIDES_KEY: overrides}


DEFAULT_PRESETS = {
    # The planned APL render: the pause shelf's cut one step past the default, so less hiss in the pauses. No programme
    # release: it gives noise back with the soft programme, and on a choir tape a learned noise judge refused that. Its
    # repair and notch keys went on 2026-12-24: five of the seven tripped a material guard on their own
    # (`docs/configuration.md`, "Two-pass v2 status").
    "planned_apl": _row(APL, {"pause_floor_hf_cut_db": 14.9}),
    # The planned cathar render: the whole tape repaired at pass 1's events. It won no group of the local tapes so far.
    "planned_cathar": _row(
        CATHAR,
        {
            # A whole tape is long enough for cathar's single-precision azimuth to repeat samples (`cathar_azimuth`).
            "cathar_azimuth_exact": True,
            "two_pass_whole_repair": True,
            "two_pass_defect_repair": True,
            "two_pass_repair_before_print": True,
            "two_pass_scene_suppress": True,
            "two_pass_gap_similarity": True,
            "two_pass_notch_spans": True,
            "two_pass_verified_repair": True,
        },
    ),
    "apl_v10": _row(
        APL,
        {
            FILL_KEY: 24.0,
            "pause_floor_hf_cut_db": 18.0,
            "linear_air_gain_db": 0.0,
            "apl_suppress_noise_bias": 2.0,
        },
    ),
    "cathar_final": _row(CATHAR, {"cathar_alpha": 1.5, "cathar_split_band_hz": 4000.0}),
    "cathar_bias4": _row(CATHAR, {"cathar_suppress_noise_bias": 4.0}),
    # The milder ladder: a group a strong preset trips a guard on may pass one step down.
    "apl_fill24": _row(APL, {FILL_KEY: 24.0}),
    "apl_bias15": _row(APL, {"apl_suppress_noise_bias": 1.5}),
    # apl_v10 without the bias: post-neural keys only, so its neural stage can replay from the stage cache.
    "apl_v10_lite": _row(APL, {FILL_KEY: 24.0, "pause_floor_hf_cut_db": 18.0, "linear_air_gain_db": 0.0}),
    "cathar_bias25": _row(CATHAR, {"cathar_suppress_noise_bias": 2.5}),
    "cathar_alpha125": _row(CATHAR, {"cathar_alpha": 1.25}),
    # The stronger ladder, so the gate can find the strongest safe step per section: the v10 loop's bias ladder
    # (1 / 1.5 / 2 / 3 / 4) past its plateau's 2, and cathar's bias past the 4 that took HT01's hiss under speech
    # from 3.57 to 0.63 dB over its threshold.
    "apl_v10_bias3": _row(
        APL,
        {
            FILL_KEY: 24.0,
            "pause_floor_hf_cut_db": 18.0,
            "linear_air_gain_db": 0.0,
            "apl_suppress_noise_bias": 3.0,
        },
    ),
    "apl_v10_bias4": _row(
        APL,
        {
            FILL_KEY: 24.0,
            "pause_floor_hf_cut_db": 18.0,
            "linear_air_gain_db": 0.0,
            "apl_suppress_noise_bias": 4.0,
        },
    ),
    "cathar_final_bias4": _row(CATHAR, {"cathar_alpha": 1.5, "cathar_split_band_hz": 4000.0, "cathar_suppress_noise_bias": 4.0}),
    "cathar_bias6": _row(CATHAR, {"cathar_suppress_noise_bias": 6.0}),
}
OVERLAY_NAME = "config.yaml"
STRATEGY_NAME = "strategy.json"
RESULT_NAME = "rendered.txt"
EXIT_MISSING_WORK_FILE = 66
STAGE_CACHE_ENV = "AI_RESTORE_STAGE_CACHE"
EVENT_LOG_ENV = "AI_RESTORE_EVENT_LOG"


def default_presets():
    """A fresh copy of the shipped preset table."""
    return json.loads(json.dumps(DEFAULT_PRESETS))


def _warn(message):
    print(f"[Warning] {message}")


def _valid_name(name):
    return isinstance(name, str) and bool(_NAME.match(name)) and name not in RESERVED_NAMES


def candidate_stem(name):
    """Keep names distinct on case-insensitive volumes and usable when a Windows device name is configured."""
    uppercase = sum(1 << position for position, char in enumerate(name) if char.isupper())
    stem = f"{name}.{uppercase:x}" if uppercase else name
    return f"_.{stem}" if stem.partition(".")[0].casefold() in _WINDOWS_DEVICES else stem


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
        and spec.get(ENGINE_KEY) in ENGINES
        and isinstance(spec.get(OVERRIDES_KEY) or {}, Mapping)
    )


def _preset(name, spec, known):
    """`{"engine", "overrides"}` for a valid preset, else None with a warning."""
    if not _valid_spec(name, spec):
        _warn(f"two_pass_presets: invalid preset {name!r} (engine one of {ENGINES}, overrides a mapping) ignored.")
        return None
    return _row(spec[ENGINE_KEY], _known_overrides(name, spec.get(OVERRIDES_KEY) or {}, known))


def normalize_presets(raw, known):
    """The shipped presets with the valid entries of `raw` over them by name, so a table copied from an older release
    never loses a preset added since; an invalid entry is dropped with a warning."""
    if not isinstance(raw, Mapping):
        if raw is not None:
            _warn(f"Invalid two_pass_presets={raw!r}; falling back to the shipped presets.")
        return default_presets()
    return {**default_presets(), **_valid_presets(raw, known)}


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
        if not isinstance(name, str) or name not in presets:
            _warn(f"two-pass candidates: unknown preset {name!r} ignored.")
        elif name not in names:
            names.append(name)
    return names


def normalize_region_candidates(raw, presets):
    """`two_pass_region_candidates`: engines, planned hiss versions or preset names, in order, each once; an unknown one dropped with a
    warning. Blank, not a list or nothing known in it reads as the shipped `REGION_CANDIDATES`; `[]` means none."""
    if raw is None:
        return list(REGION_CANDIDATES)
    names = _known_names(raw, {**dict.fromkeys(ENGINES + DERIVED_CANDIDATES), **presets}) if isinstance(raw, (list, tuple)) else None
    if names or raw in ([], ()):
        return names
    _warn(f"Invalid two_pass_region_candidates={raw!r}; falling back to {', '.join(REGION_CANDIDATES)}.")
    return list(REGION_CANDIDATES)


def older_gate_defaults(user_config, region_select):
    """The gate defaults of a configuration written before v1.5.2's planned two-pass: `region_select` (its own value) off
    and no gate key named, so both gates and the tape context stay off as they were; `{}` (the shipped defaults) otherwise."""
    if region_select or any(key in user_config for key in GATE_KEYS):
        return {}
    return dict.fromkeys(OLDER_OFF, False)


def normalize(defaults, known):
    """Normalises `two_pass_presets` and `two_pass_candidates` in `defaults` against the `known` keys."""
    defaults["two_pass_presets"] = normalize_presets(defaults.get("two_pass_presets"), known)
    defaults["two_pass_candidates"] = normalize_candidates(defaults.get("two_pass_candidates"), defaults["two_pass_presets"])


def yaml_safe(value):
    """`value` as plain YAML data: mappings and sequences recursively, numpy values as Python's, a Path as its text."""
    if isinstance(value, Mapping):
        return {str(key): yaml_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [yaml_safe(item) for item in value]
    return _yaml_scalar(value)


def _yaml_scalar(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return yaml_safe(value.tolist())
    if isinstance(value, Path):
        return str(value)
    return value


def overlay(config, overrides):
    """The child's configuration: `config` with `overrides`, two-pass off and no presets of its own, as YAML data."""
    data = dict(config)
    data.update(overrides)
    data.update({"two_pass_enable": False, "two_pass_candidates": []})
    return yaml_safe(data)


def write_overlay(folder, config, overrides):
    """Writes the overlay configuration into `folder/config.yaml`; returns its path."""
    import yaml

    path = Path(folder) / OVERLAY_NAME
    path.write_text(yaml.safe_dump(overlay(config, overrides), sort_keys=True, allow_unicode=True), encoding="utf-8")
    return path


def _is_step_sidecar(path):
    """Whether `path` is a cathar CLI step's sidecar (`cathar._run_cathar_step`) beside its output WAV."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and set(data) == {"command", "input_sha256"} and path.with_suffix(".wav").is_file()


def _ran_clean(marker):
    """Whether a group render's marker (`two_pass_reuse.read_marker`) says it ran clean."""
    return bool(marker) and marker.get("clean") is True


def _copy_steps(own, seeded):
    """Copies `own`'s CLI step outputs and sidecars into `seeded`; returns how many steps it copied."""
    copied = 0
    for sidecar in filter(_is_step_sidecar, own.rglob("*.json")):
        target = seeded / sidecar.relative_to(own)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sidecar.with_suffix(".wav"), target.with_suffix(".wav"))
        shutil.copy2(sidecar, target)
        copied += 1
    return copied


def seed_from(group_dir, preset_dir, engine):
    """Copies the group's cathar CLI step outputs and their sidecars into the preset's folder, once.

    Only cathar is seeded: an APL preset's folder must start empty, or the stage cache refuses to store its neural
    output (a decrackle step of the APL chain carries a sidecar too). Only the sidecar-keyed steps are seeded:
    cathar re-runs a step whose command or input changed. The Python stages after cathar (the reference suppressor,
    the pause floor, the polish) skip on any output of the same name, so
    seeding theirs would reuse outputs made from the old denoise. Only a group render whose marker says clean is
    seeded (a degraded render is never reused); the seed marker keeps the folder from being cleared
    (`two_pass_reuse.prepare`).
    """
    from . import two_pass_reuse  # imported here: config imports this module, and two_pass_reuse imports config

    own, seeded = Path(group_dir) / engine, Path(preset_dir) / engine
    if engine != CATHAR or seeded.exists() or not _ran_clean(two_pass_reuse.read_marker(own)):
        return
    if _copy_steps(own, seeded):
        two_pass_reuse.mark_seeded(seeded)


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


def child_env(overlay_path, stage_cache=None):
    """The child's environment additions: its overlay, this process as its parent, the repository on its path and,
    unless the parent's environment names one, `stage_cache`; the parent's own environment is left alone."""
    from . import batch_parent
    from .config import CONFIG_ENV

    paths = [str(repo_root())] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    env = {
        CONFIG_ENV: str(Path(overlay_path).resolve()),
        batch_parent.PARENT_ENV: batch_parent.token(),
        "PYTHONPATH": os.pathsep.join(paths),
    }
    if stage_cache is not None and not os.environ.get(STAGE_CACHE_ENV, "").strip():
        env[STAGE_CACHE_ENV] = str(Path(stage_cache).resolve())
    return env


def _encode(value):
    """`value` as JSON data that keeps its types: mappings (any keys), tuples, Paths and numpy values are tagged."""
    for kind, encode in _ENCODERS:
        if isinstance(value, kind):
            return encode(value)
    return value


def _encode_numpy(value):
    return {"__numpy__": value.tolist(), "dtype": str(value.dtype), "array": isinstance(value, np.ndarray)}


_ENCODERS = (
    (dict, lambda value: {"__dict__": [[_encode(key), _encode(item)] for key, item in value.items()]}),
    (tuple, lambda value: {"__tuple__": [_encode(item) for item in value]}),
    (list, lambda value: [_encode(item) for item in value]),
    (Path, lambda value: {"__path__": str(value)}),
    ((np.ndarray, np.generic), _encode_numpy),
)


def _decode(value):
    """The inverse of `_encode`."""
    if isinstance(value, list):
        return [_decode(item) for item in value]
    if isinstance(value, dict):
        return _decode_tagged(value)
    return value


def _decode_numpy(value):
    array = np.array(value["__numpy__"], dtype=value["dtype"])
    return array if value["array"] else array[()]


_DECODERS = {
    "__dict__": lambda value: {_decode(key): _decode(item) for key, item in value["__dict__"]},
    "__tuple__": lambda value: tuple(_decode(item) for item in value["__tuple__"]),
    "__path__": lambda value: Path(value["__path__"]),
    "__numpy__": _decode_numpy,
}


def _decode_tagged(value):
    """A tagged value back as its type."""
    tag = next(tag for tag in _DECODERS if tag in value)
    return _DECODERS[tag](value)


def dump_strategy(strategy, path):
    """Writes `strategy` so `load_strategy` returns an equal one (tuples, Paths, numpy values and key types kept)."""
    Path(path).write_text(json.dumps(_encode(strategy)), encoding="utf-8")


def load_strategy(path):
    """The strategy `dump_strategy` wrote."""
    return _decode(json.loads(Path(path).read_text(encoding="utf-8")))


def read_result(preset_dir):
    """The restored WAV the child recorded, or None when there is none or it lies outside `preset_dir` (the child
    renders into its own folder, so a path elsewhere is not its render)."""
    path = Path(preset_dir) / RESULT_NAME
    if not path.is_file():
        return None
    recorded = path.read_text(encoding="utf-8").strip()
    # The recorded path is only compared, never opened: the WAV returned is one found in `preset_dir` itself.
    found = [wav.resolve() for wav in Path(preset_dir).resolve().rglob("*.wav") if str(wav.resolve()) == recorded]
    return found[0] if found else None


CHILD_TIMEOUT_PER_SECOND = 20.0
CHILD_TIMEOUT_BASE_S = 1800.0


def child_timeout(source):
    """Seconds a preset child may run before it counts as hung: 20 x the group's audio length + 1800 s.

    Quality before speed: the bound only catches a real hang (a CUDA deadlock, a stuck ffmpeg), never a slow render.
    """
    import soundfile as sf

    try:
        length = sf.info(str(source)).duration
    except (OSError, RuntimeError):  # sf.LibsndfileError is a RuntimeError
        length = 0.0
    return CHILD_TIMEOUT_PER_SECOND * length + CHILD_TIMEOUT_BASE_S


def _overlay_data(overlay_path):
    """The child overlay mapping, empty for another YAML type; an unreadable job file is fatal."""
    import yaml

    from . import memory_guard

    path = Path(overlay_path)
    try:
        overlay = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise memory_guard.VanishedWorkFile(f"unreadable preset overlay: {path}") from exc
    return overlay if isinstance(overlay, Mapping) else {}


def _child_strategy(engine, strategy, overlay_path):
    """Apply the child's repair-map filter without changing the parent's mode or its shared strategy."""
    from . import two_pass_cathar_auto

    if not isinstance(strategy, dict) or two_pass_cathar_auto.MAP_KEY not in strategy:
        return strategy
    return two_pass_cathar_auto.for_render(engine, strategy, _overlay_data(overlay_path))


def _timeline_requested(overlay_path):
    """Whether the already-written child overlay requests pass 1's timeline."""
    from .two_pass_maps import timeline_enabled

    return timeline_enabled(_overlay_data(overlay_path))


def _reusable_result(preset_dir, engine, strategy, overlay_path):
    """Check the previous child's marker before accepting its receipt. A fresh result is read unconditionally."""
    from . import analysis_timeline, two_pass_reuse

    if not (Path(preset_dir) / RESULT_NAME).is_file():
        return None
    wanted = two_pass_reuse.digest(preset_dir, engine, _child_strategy(engine, strategy, overlay_path))
    if not two_pass_reuse.reusable(Path(preset_dir) / engine, wanted):
        return None
    if _timeline_requested(overlay_path):
        analysis_timeline.require_child_inputs(preset_dir)
    return read_result(preset_dir)


def _child_failure(preset_dir, exc):
    """Preserve the child's missing-work-file verdict even when the command runner truncated the traceback."""
    import subprocess

    from . import memory_guard

    if isinstance(exc, subprocess.CalledProcessError) and exc.returncode == EXIT_MISSING_WORK_FILE:
        return memory_guard.VanishedWorkFile(f"preset render in {preset_dir} lost a work file")
    return RuntimeError(f"preset render in {preset_dir} failed: {exc}")


def run_child(source, preset_dir, engine, strategy, overlay_path, stage_cache=None, duration=None):
    """Renders `source` with `engine` in a child reading `overlay_path`, into `preset_dir`; returns the restored WAV.

    The child keeps the parent's working directory, so relative paths in the settings resolve as the parent's do.
    Raises RuntimeError when the child fails or records no output. Resume requires a clean marker for the same inputs.
    Whole-tape alternates take the video's duration. Group renders use the length of their padded WAV.
    """
    import subprocess

    from .utils import log_msg, run_command_with_progress

    done = _reusable_result(preset_dir, engine, strategy, overlay_path)
    if done is not None:
        return done
    dump_strategy(strategy, Path(preset_dir) / STRATEGY_NAME)
    try:
        cmd = child_command(source, preset_dir, engine, duration)
        limit = child_timeout(source)
        run_command_with_progress(cmd, env=child_env(overlay_path, stage_cache), description="Two-pass preset", timeout=limit)
    except subprocess.TimeoutExpired as exc:
        log_msg(f"    [Two-pass] WARNING: preset child in {preset_dir} hung past {limit:.0f} s; killed.", level="WARNING")
        raise RuntimeError(f"preset render in {preset_dir} timed out after {limit:.0f} s") from exc
    except Exception as exc:
        raise _child_failure(preset_dir, exc) from exc
    wav = read_result(preset_dir)
    if wav is None:
        raise RuntimeError(f"preset render in {preset_dir} recorded no output")
    return wav
