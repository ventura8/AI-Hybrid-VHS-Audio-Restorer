"""Two-pass render stamps: a stable hash of a render's inputs and the folder it lives in (`modules/two_pass.py`).

A group or preset folder holds a fingerprint of everything its render read; a resume keeps the folder only when the
stamp matches, so a segmentation or settings change re-renders rather than reuse another render's files.
"""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from . import config as cfg
from . import control_table, hygiene, track_flip, verified_cache
from .channel_match import REVISION as CHANNEL_REVISION

FINGERPRINT = "fingerprint.txt"


def fingerprint(*parts):
    """A stable hash of `parts` (JSON, keys sorted and read as text, numpy values in full, anything else by its text)."""
    return hashlib.sha256(json.dumps(_plain(parts), sort_keys=True, default=_json_default).encode("utf-8")).hexdigest()


def _plain(value):
    """`value` with every mapping's keys as text (mixed or numpy keys cannot be sorted) and numpy values as Python's:
    an array in full, as its text elides a long one and two would collide."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    return _plain_item(value)


def _plain_item(value):
    """A sequence's items made plain, a numpy value as Python's (an array in full), anything else as it is."""
    if isinstance(value, (list, tuple, set, frozenset)):
        return _plain_sequence(value)
    return value.tolist() if isinstance(value, (np.ndarray, np.generic)) else value


def _plain_sequence(value):
    """A list's or tuple's items made plain in order; a set's sorted by their text (its order differs per process)."""
    items = [_plain(item) for item in value]
    return sorted(items, key=str) if isinstance(value, (set, frozenset)) else items


def _json_default(value):
    """Anything JSON cannot write, by its text."""
    return str(value)


# Settings that cannot change a render: a resume after toggling them keeps its renders.
# The preset table and its candidates: a preset's render lives in its own folder, stamped by its overrides
# (`_preset_stamp`), so enabling one keeps the group's engine renders.
# The gate's switches change which renders exist or how the gate judges them, never a render's content.
NON_RENDER_KEYS = (
    "debug_logging",
    "batch_jobs",
    "extensions",
    "two_pass_candidates",
    "two_pass_presets",
    "two_pass_seam_fade",
    "two_pass_preset_min_s",
    "two_pass_cluster_gate",
    "two_pass_engine_candidate",
    "two_pass_judge_own_span",
    "two_pass_gate_tape_context",
    "two_pass_gate_whole_file_check",
    "two_pass_gate_whole_file_cumulative",
    "two_pass_gate_strict",
    "two_pass_gate_defects",
    "separator_cache_enable",
    "two_pass_concurrent_cathar",
    "two_pass_parallel",
    "two_pass_search",
    "two_pass_search_knobs",
    # The switch and the region choice add renders in folders of their own (each stamped by its overlay) and move the
    # blend; the padding a switch widens is in the group's own stamp.
    "two_pass_model_switch",
    "two_pass_region_select",
    "two_pass_region_candidates",
    "two_pass_one_scene_regions",
    "two_pass_blend_ramp_s",
    # The engine pick's route (judge.prefer) chooses among renders, never changes one.
    "ear_judge_prefer_music",
    # The final stitch (`two_pass_stitch._half_fade`) is rewritten on every run, never reused from a stamped folder.
    "two_pass_crossfade_s",
    # The ear pick renders the other engine in its own stamped folder and chooses; the model candidates feed
    # `two_pass_candidates` (modules/model_switch.py), each preset stamped by its overrides. `ear_listener` stays in:
    # the critical level it sets moves the defect map's audibility and the audible hum notch (renders).
    "two_pass_engine_ear_pick",
    "two_pass_ear_pick_min_s",
    "two_pass_model_candidates",
)


def _curve_stamp(settings):
    """Only active curves depend on the calculation revision. Invalid tables fall back to zero at config load."""
    key = "two_pass_control_curves"
    if not cfg._coerce_bool(settings.get(key, False), key, False):
        return []
    try:
        table = control_table.parse_table(settings.get("two_pass_control_table"))
    except ValueError:
        return []
    return control_table.calculation_stamp(table)


def render_flag(key, overrides):
    """A default-off render switch after the child's typed configuration overrides."""
    if overrides and key in overrides:
        return cfg._coerce_bool(overrides[key], key, False)
    return getattr(cfg, key.upper())


def _linear_cap_enabled(overrides):
    """The cap needs tracking. A child can turn tracking on when the parent disabled the requested cap."""
    if not render_flag("two_pass_tracked_print", overrides):
        return False
    if overrides and "two_pass_linear_hiss_cap" not in overrides:
        return cfg.CONFIG.get("two_pass_linear_hiss_cap", False)
    return render_flag("two_pass_linear_hiss_cap", overrides)


def _render_revisions(settings, overrides):
    """Calculation revisions outside the configuration values themselves."""
    revisions = [*_curve_stamp({**settings, **(overrides or {})}), CHANNEL_REVISION]
    # Older children could silently use the launch configuration or render without a required timeline or warp.
    if overrides is not None:
        revisions.append("verified-child-v2")
    if render_flag("two_pass_verified_repair", overrides):
        revisions.append(verified_cache.REVISION)
    if _linear_cap_enabled(overrides):
        revisions.append(track_flip.DETECTOR_REVISION)
    return revisions


def config_digest(overrides=None):
    """A hash of the configuration values a render depends on (`cfg.CONFIG` without `NON_RENDER_KEYS`): a resume
    after a settings change re-renders rather than reuse a render made under the old ones."""
    settings = {key: value for key, value in cfg.CONFIG.items() if key not in NON_RENDER_KEYS}
    return fingerprint(settings, *_render_revisions(settings, overrides))


def _clear(folder):
    """Removes `folder`'s tree. A judge scratch folder Windows still holds mapped (`hygiene.remove_scratch`, retried,
    WARNING logged) is left behind with its ancestors; any other failure raises as `shutil.rmtree` does."""
    kept = [scratch for scratch in hygiene.judge_scratch_dirs(folder) if not hygiene.remove_scratch(scratch)]
    if not kept:
        shutil.rmtree(folder)
        return

    def _skip_kept(_function, path, exc):
        if not any(_holds(Path(path), scratch) for scratch in kept):
            raise exc

    shutil.rmtree(folder, onexc=_skip_kept)


def _holds(path, scratch):
    """Whether `path` is a kept scratch folder, inside one, or one of its ancestors (non-empty while it stays)."""
    return path == scratch or scratch in path.parents or path in scratch.parents


def fresh_dir(folder, stamp):
    """`folder` ready for a render whose inputs hash to `stamp`: cleared first when it holds another one's files.

    Group folders are named by position and every stage skips on an existing output, so a resume after a segmentation
    (or settings) change would otherwise reuse a different group's renders.
    """
    folder = Path(folder)
    path = folder / FINGERPRINT
    held = path.read_text(encoding="utf-8") if path.exists() else None
    if held != stamp and folder.exists():
        _clear(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(stamp, encoding="utf-8")
    return folder


def clear_tree(folder):
    """Removes `folder`'s tree as `fresh_dir` does (a judge scratch folder Windows still holds is left behind)."""
    _clear(Path(folder))
