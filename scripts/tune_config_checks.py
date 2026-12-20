"""The tuning sweep's settings checks: a variant's overrides against the app's typed settings, its
config.yaml, and what a fresh interpreter resolves it to.

Split out of `tune_restoration.py`, which re-exports every name."""

import json
import os
import subprocess
from pathlib import Path

import yaml

from modules import config as config_mod
from modules import control_table

REPO = Path(__file__).resolve().parent.parent
PROBE_RATIO_KEY = "cathar_noiseprint_duration_s"
RESOLVE_TIMEOUT_S = 300


def known_config_fields():
    """`{name: (type, minimum, maximum)}` for every typed setting, plus the choice and string ones."""
    fields = {}
    for row in config_mod._NUMERIC_CONFIG_FIELDS:
        fields[row[0]] = (row[1], row[3] if len(row) > 3 else None, row[4] if len(row) > 4 else None)
    for name, _default in config_mod._BOOL_CONFIG_FIELDS:
        fields[name] = (bool, None, None)
    fields["cathar_denoise_method"] = (set(config_mod.VALID_CATHAR_DENOISE_METHODS), None, None)
    fields["cathar_declip_mode"] = (set(config_mod.VALID_CATHAR_DECLIP_MODES), None, None)
    fields["cathar_dehum_freq"] = ({config_mod.CATHAR_DEHUM_FREQ_SCANNER, 0}, None, None)
    fields["cathar_noiseprint_shallow_action"] = (set(config_mod.VALID_CATHAR_NOISEPRINT_SHALLOW_ACTIONS), None, None)
    fields["cathar_noiseprint_method"] = (set(config_mod.VALID_CATHAR_NOISEPRINT_METHODS), None, None)
    fields["pause_floor_target"] = (set(config_mod.VALID_PAUSE_FLOOR_TARGETS), None, None)
    fields["pause_floor_shape"] = (set(config_mod.VALID_PAUSE_FLOOR_SHAPES), None, None)
    fields["pause_floor_deficit"] = (set(config_mod.VALID_PAUSE_FLOOR_DEFICITS), None, None)
    fields["linear_air_gate"] = (set(config_mod.VALID_LINEAR_AIR_GATES), None, None)
    fields["apl_burst_ceiling"] = (set(config_mod.VALID_APL_BURST_CEILINGS), None, None)
    fields["mux_sample_rate"] = (set(config_mod.VALID_MUX_SAMPLE_RATES), None, None)
    fields["azimuth_estimate_method"] = (set(config_mod.VALID_AZIMUTH_ESTIMATE_METHODS), None, None)
    fields["crt_detect_mode"] = (set(config_mod.VALID_CRT_DETECT_MODES), None, None)
    fields["scanner_mains_vote"] = (set(config_mod.VALID_SCANNER_MAINS_VOTES), None, None)
    fields["apl_neural_model"] = (str, None, None)
    # Validate the table with the parser the app uses before applying its fallback.
    fields["two_pass_control_table"] = (str, None, None)
    fields["two_pass_control_audibility"] = (set(config_mod.VALID_TWO_PASS_CONTROL_AUDIBILITIES), None, None)
    # `auto` or 1..16 (modules/batch_jobs.py); a tuning run pins 1 so each candidate renders alone.
    fields["batch_jobs"] = (int, 1, config_mod._batch_jobs.MAX_JOBS)
    # A list of preset names from the preset table (modules/two_pass_presets.py), each checked as a choice.
    fields["two_pass_candidates"] = (set(config_mod.TWO_PASS_PRESETS), None, None)
    fields["two_pass_seam_fade"] = ({"linear", "adaptive"}, None, None)
    return fields


# Settings whose value is a list of choices rather than one.
LIST_FIELDS = ("two_pass_candidates",)


def _choice_problem(name, value, choices):
    """A choice outside the set; a bool is never one (False == 0 would pass cathar_dehum_freq's {'scanner', 0})."""
    if name in LIST_FIELDS:
        return _list_problem(name, value, choices)
    if value in choices and not isinstance(value, bool):
        return None
    return f"{name}: {value!r} is not one of {sorted(choices, key=str)}"


def _list_problem(name, value, choices):
    """A list setting that is not a list of choices from the set."""
    if not isinstance(value, list):
        return f"{name}: expected a list, got {value!r}"
    bad = [item for item in value if item not in choices]
    return f"{name}: {bad!r} not among {sorted(choices)}" if bad else None


def _problem(name, value, spec):
    kind, low, high = spec
    if isinstance(kind, set):
        return _choice_problem(name, value, kind)
    if kind is bool or kind is str:
        return _typed_problem(name, value, kind)
    return _number_problem(name, value, low, high)


def _table_problem(name, value):
    if not isinstance(value, str):
        return f"{name}: expected a table string"
    try:
        control_table.parse_table(value)
    except ValueError as exc:
        return f"{name}: {exc}"
    return None


def _typed_problem(name, value, kind):
    """Validate a boolean, a table line or a bare model filename."""
    if name == "two_pass_control_table":
        return _table_problem(name, value)
    if kind is bool:
        return None if isinstance(value, bool) else f"{name}: expected true/false, got {value!r}"
    return None if config_mod._is_bare_filename(str(value)) else f"{name}: model names must be bare filenames"


def _number_problem(name, value, low, high):
    """A numeric setting that is not a number (a bool is not one) or falls outside its range."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f"{name}: expected a number, got {value!r}"
    return _range_problem(name, value, low, high)


def _range_problem(name, value, low, high):
    if low is not None and value < low:
        return f"{name}: {value} is under the minimum {low}"
    if high is not None and value > high:
        return f"{name}: {value} is over the maximum {high}"
    return None


def validate_overrides(overrides, fields=None):
    """Problems with a variant's overrides against the app's own typed settings; empty when it is sound."""
    fields = fields or known_config_fields()
    problems = []
    for name, value in overrides.items():
        if name not in fields:
            problems.append(f"{name}: not a setting the app reads")
            continue
        problem = _problem(name, value, fields[name])
        if problem:
            problems.append(problem)
    return problems


def check_probe_material(grid, manifest):
    """cathar variants whose stitched probe would not engage on the shortest excerpt."""
    shortest = min([row["probed_s"] or 0.0 for row in manifest["excerpts"]], default=0.0)
    problems = []
    for engine, spec in grid["engines"].items():
        if spec["process_mode"] == "cathar":
            problems += _probe_problems(engine, grid["variants"].get(engine, {}), shortest)
    return problems


def _probe_problems(engine, variants, shortest):
    problems = []
    for name, overrides in variants.items():
        needed = 20.0 * float((overrides or {}).get(PROBE_RATIO_KEY, config_mod.CATHAR_NOISEPRINT_DURATION_S))
        if needed > shortest:
            problems.append(f"{engine}__{name}: needs {needed:.0f} s of material, shortest excerpt is {shortest:.1f} s")
    return problems


def engine_env(engine_spec, repo=None):
    """Extra environment for an engine's child processes (`env:` in the grid); a value naming a repo path is made absolute."""
    env = {}
    for key, value in (engine_spec.get("env") or {}).items():
        candidate = Path(repo or REPO) / str(value)
        env[key] = str(candidate.resolve()) if candidate.exists() else str(value)
    return env


def materialise_config(repo_config_text, process_mode, overrides):
    """The repo config.yaml with `process_mode` and the overrides applied; unknown keys survive the round trip."""
    config = yaml.safe_load(repo_config_text) or {}
    config["process_mode"] = process_mode
    config.update(overrides)
    return yaml.safe_dump(config, sort_keys=False, allow_unicode=True)


def resolved_config(variant_dir, python, extra_env=None, repo=None):
    """CONFIG as a fresh interpreter launched in `variant_dir` resolves it."""
    code = "import json, modules.config as c; print(json.dumps(c.CONFIG, default=str))"
    env = {**os.environ, **(extra_env or {}), "PYTHONPATH": str(repo or REPO), "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run(
        [python, "-c", code],
        cwd=str(variant_dir),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
        timeout=RESOLVE_TIMEOUT_S,
    )
    return json.loads(result.stdout.strip().splitlines()[-1])


def assert_overrides_resolved(overrides, resolved):
    """Overrides the app silently reverted (a bound, a normaliser, a typo)."""
    reverted = []
    for name, value in overrides.items():
        seen = resolved.get(name)
        same = str(seen).lower() == str(value).lower() if isinstance(value, bool) else _close(seen, value)
        if not same:
            reverted.append(f"{name}: wanted {value!r}, app resolved {seen!r}")
    return reverted


def _close(seen, value):
    try:
        return abs(float(seen) - float(value)) < 1e-9
    except (TypeError, ValueError):
        return str(seen) == str(value)
