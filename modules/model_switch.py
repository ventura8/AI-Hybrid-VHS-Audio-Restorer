"""The neural model switch: candidate models in place of the chain's neural stage, and their two-pass presets.

`neural_model_switch` names the model `processing._run_neural_model` runs in place of the
chain's own (DeepFilterNet3 or the separator): `deepfilternet3` (`modules/dfn_denoise.py`, at
`dfn_atten_lim_db`) or `historical_music` (`modules/historical_music_denoise.py`). Empty, the
default, changes nothing. The switch reaches the modes whose neural stage that is
(`auto_pure_linear`, `denoise_only`); a model that is not provisioned or fails falls back to
the chain's own, except in a two-pass switch candidate, which then fails and is left out.

`two_pass_model_candidates` lists the switch's models two-pass also renders for each group: each
becomes an `auto_pure_linear` preset named `model_<name>` (`neural_model_switch` set in its
overlay) and joins `two_pass_candidates`, where the incumbent gate weighs it like any preset.
`[]`, the default, adds none, so every output keeps its bytes until the AI ear confirms one.
"""

from collections.abc import Mapping

from .tonal_persistence import material_is_music

DFN3, HISTORICAL = "deepfilternet3", "historical_music"
CHOICES = (DFN3, HISTORICAL)
# The material each model serves: DeepFilterNet3 is a speech model, the historical denoiser a music one. A group or
# tape whose tonal persistence reads the other material never renders or runs it.
SERVES_MUSIC = {DFN3: False, HISTORICAL: True}
SWITCH_KEY, PRESETS_KEY, LIST_KEY = "neural_model_switch", "two_pass_model_candidates", "two_pass_candidates"
PRESET_PREFIX = "model_"


def _warn(message):
    print(f"[Warning] {message}")


def normalize_switch(raw):
    """The switch's model, or "" (off) for an empty or unknown value (warned)."""
    token = "" if raw is None else str(raw).strip().lower()
    if token in CHOICES or not token:
        return token
    _warn(f"Invalid {SWITCH_KEY}={raw!r}; expected one of {CHOICES} or empty. The chain's own model runs.")
    return ""


def normalize_models(raw):
    """The two-pass model list: known names in order, each once; anything else dropped with a warning."""
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        _warn(f"Invalid {PRESETS_KEY}={raw!r}; no model presets run.")
        return []
    return _known_models(raw)


def _known_models(raw):
    """The known names of `raw` in order, each once; each unknown one warned about."""
    for name in set(map(str, raw)) - set(CHOICES):
        _warn(f"{PRESETS_KEY}: unknown model {name!r} ignored (one of {CHOICES}).")
    return list(dict.fromkeys(name for name in raw if name in CHOICES))


def preset_name(model):
    """The preset a model renders as."""
    return f"{PRESET_PREFIX}{model}"


def preset_row(model):
    """The preset table row: `auto_pure_linear` with the switch set to `model`."""
    return {"engine": "auto_pure_linear", "overrides": {SWITCH_KEY: model}}


def normalize(defaults):
    """Normalises both keys in `defaults` and adds each listed model's preset to the table and the candidates.

    Runs after `two_pass_presets.normalize`, so the rows it adds are already in their normalised form.
    """
    defaults[SWITCH_KEY] = normalize_switch(defaults.get(SWITCH_KEY))
    defaults[PRESETS_KEY] = normalize_models(defaults.get(PRESETS_KEY))
    presets = defaults.get("two_pass_presets")
    # With `two_pass_model_switch` on, region-switch offers the listed models itself (modules/two_pass_switch.py,
    # whole-tape prints and the gain-domain blend), so they are not rendered a second time as presets.
    if isinstance(presets, Mapping) and not defaults.get("two_pass_model_switch"):
        _add_presets(defaults, presets)


def _add_presets(defaults, presets):
    """Each listed model's preset row in `presets` and its name in the candidates, once."""
    candidates = list(defaults.get(LIST_KEY) or [])
    for model in defaults[PRESETS_KEY]:
        presets[preset_name(model)] = preset_row(model)
        if preset_name(model) not in candidates:
            candidates.append(preset_name(model))
    defaults[LIST_KEY] = candidates


def serves(model, strategy, floor):
    """Whether `model` serves the strategy's material (`material_is_music` at `floor`); "" (off) serves any."""
    return not model or SERVES_MUSIC.get(model) == material_is_music(strategy, floor)


def for_material(model, strategy, floor):
    """`model` where it serves the strategy's material, else "" (the chain's own model runs)."""
    return model if serves(model, strategy, floor) else ""


class CandidateUnavailable(RuntimeError):
    """A two-pass switch candidate's model is missing or failed: the candidate is left out, never the chain's model."""


CANDIDATE_KEY = "model_candidate"


def marked(overrides):
    """A two-pass child's overrides, marked `model_candidate: true` when they name a model: the render exists to
    judge that model, so a missing or failed one fails it. Overrides naming none are returned as they were."""
    return {**overrides, CANDIDATE_KEY: True} if overrides.get(SWITCH_KEY) else overrides


def in_switch_candidate():
    """Whether this render is a two-pass candidate for a named model: a `model_<name>` preset or alternate
    (`model_candidate`, set by `marked`) or a switch candidate (`modules/two_pass_switch.py` sets `tape_context_dir`)."""
    from . import config

    return bool(config.CONFIG.get(CANDIDATE_KEY)) or bool(str(config.CONFIG.get("tape_context_dir") or "").strip())


def _no_fallback(model):
    """A fallback that fails the candidate render, so the gate keeps the incumbent instead of a mislabelled render."""

    def fail():
        raise CandidateUnavailable(f"{model} is not provisioned or failed; the switch candidate is left out.")

    return fail


def run_or(model, input_wav, audio_dir, fallback, atten_lim_db):
    """The switched model's output for `input_wav`, or `fallback()` when the switch is off or the model unavailable.

    In a two-pass switch candidate (`in_switch_candidate`) a missing or failed model raises `CandidateUnavailable`
    instead: the render fails and the candidate is absent, so its name never labels the chain's own model."""
    if model and in_switch_candidate():
        fallback = _no_fallback(model)
    if model == DFN3:
        from . import dfn_denoise

        return dfn_denoise.denoise_or(input_wav, audio_dir / "dfn3_denoised", fallback, atten_lim_db)
    if model == HISTORICAL:
        from . import historical_music_denoise

        return historical_music_denoise.denoise_or(input_wav, audio_dir / "historical_denoised", fallback)
    return fallback()
