"""The stage cache's post-neural allowlist, frozen against the code: every read of an allowlisted key is after the cached point.

A key on `POST_NEURAL_CONFIG_KEYS` is left out of the cache key, so a read of it inside the
cached stages would let a changed setting replay a stale render. These tests scan every module
for each key's constant (as a name, an attribute, a `_get_config_val("X")` string) and its raw
key string, and check every read against the read-site table below: a new read anywhere else
fails here first. `test_stage_cache_reach.py` checks the other half: nothing the cached stages
can reach reads one of these keys.
"""

import ast
import re
from pathlib import Path

from modules import stage_cache_key

MODULES = Path(stage_cache_key.__file__).resolve().parent
# two_pass_presets.py and two_pass_search.py name keys as a preset or knob table's data (written into a child's
# config.yaml); two_pass_search.py reads only the two two_pass_search switches, never a render setting. model_switch.py
# adds its presets to those tables while config.py normalises them, and reads no render setting. config_edit.py is the
# text interface's editor: it judges config.yaml as config.py does, and no render imports it.
SKIPPED = {
    "config.py",
    "config_edit.py",
    "stage_cache.py",
    "stage_cache_key.py",
    "two_pass_presets.py",
    "two_pass_search.py",
    "model_switch.py",
}
WHOLE = "*"

# key -> (constant in modules/config.py, the sites allowed to read it: "<module>:<qualified function>" or "<module>:*").
READ_SITES = {
    # "two_pass_stamps.py:<module>" is the key's name in NON_RENDER_KEYS (left out of the resume digest), never a read.
    # The post-neural air gate reads whether the polish has a shelf to skip.
    "enable_linear_air": ("ENABLE_LINEAR_AIR", {"filters.py:_build_linear_air_filter", "post_neural_suppress.py:_shelf_on"}),
    "linear_air_gain_db": ("LINEAR_AIR_GAIN_DB", {"filters.py:_build_linear_air_filter", "post_neural_suppress.py:_shelf_on"}),
    "linear_air_freq_hz": ("LINEAR_AIR_FREQ_HZ", {"filters.py:_build_linear_air_filter"}),
    # The polish expander; processing's background expander runs only in hybrid and auto_pure.
    "enable_dynamic_expander": ("ENABLE_DYNAMIC_EXPANDER", {"filters.py:_append_expander_stage", "processing.py:_expand_background_step"}),
    # The raw string is also the name of the post-neural stage setting the step takes (POST_NEURAL_STAGES).
    "expander_depth_db": (
        "EXPANDER_DEPTH_DB",
        {
            "filters.py:_build_full_audio_expander_filter",
            "processing.py:<module>",
            "processing.py:_denoise_and_polish_full_audio_step",
        },
    ),
    "expander_knee_offset_db": ("EXPANDER_KNEE_OFFSET_DB", {"filters.py:_build_full_audio_expander_filter"}),
    # The polish expander's compand timing, read beside its depth and knee.
    "expander_attack_s": ("EXPANDER_ATTACK_S", {"filters.py:_build_full_audio_expander_filter"}),
    "expander_decay_s": ("EXPANDER_DECAY_S", {"filters.py:_build_full_audio_expander_filter"}),
    "apl_expander_depth_db": ("APL_EXPANDER_DEPTH_DB", {"modes/auto_pure_linear.py:AutoPureLinearMode.restore_step.denoise_step"}),
    "apl_enable_sibilant_guard": ("APL_ENABLE_SIBILANT_GUARD", {"sibilant_guard.py:*"}),
    "apl_sibilant_mix": ("APL_SIBILANT_MIX", {"sibilant_guard.py:*"}),
    "apl_sibilant_guard_hz": ("APL_SIBILANT_GUARD_HZ", {"sibilant_guard.py:*"}),
    "apl_sibilant_hf_share_min": ("APL_SIBILANT_HF_SHARE_MIN", {"sibilant_guard.py:*"}),
    "enable_pause_floor": ("ENABLE_PAUSE_FLOOR", {"pause_floor.py:*"}),
    "two_pass_control_table": ("TWO_PASS_CONTROL_TABLE", {"control_curves.py:*", "two_pass_stamps.py:_curve_stamp"}),
    "two_pass_control_audibility": ("TWO_PASS_CONTROL_AUDIBILITY", {"control_curves.py:*"}),
    "pause_floor_fill_db": ("PAUSE_FLOOR_FILL_DB", {"pause_floor.py:*"}),
    "pause_floor_quiet_percentile": ("PAUSE_FLOOR_QUIET_PERCENTILE", {"pause_floor.py:*"}),
    "pause_floor_target": ("PAUSE_FLOOR_TARGET", {"pause_floor.py:*"}),
    "pause_floor_shape": ("PAUSE_FLOOR_SHAPE", {"two_pass_skip.py:<module>", "pause_floor.py:*"}),
    "pause_floor_shelf_hz": ("PAUSE_FLOOR_SHELF_HZ", {"two_pass_skip.py:<module>", "pause_floor.py:*"}),
    "pause_floor_hf_cut_db": ("PAUSE_FLOOR_HF_CUT_DB", {"two_pass_skip.py:<module>", "pause_floor.py:*"}),
    "pause_floor_deficit": ("PAUSE_FLOOR_DEFICIT", {"two_pass_skip.py:<module>", "pause_floor.py:*"}),
    "pause_floor_suppressed_only": ("PAUSE_FLOOR_SUPPRESSED_ONLY", {"pause_floor.py:*"}),
    "pause_floor_dead_pauses": ("PAUSE_FLOOR_DEAD_PAUSES", {"pause_floor.py:*"}),
    # The post-neural hiss stages: the suppressor's gate and the air shelf's gate, and the level restore.
    "apl_post_neural_suppress": ("APL_POST_NEURAL_SUPPRESS", {"post_neural_suppress.py:*"}),
    "apl_post_neural_suppress_floor_gap_db": ("APL_POST_NEURAL_SUPPRESS_FLOOR_GAP_DB", {"post_neural_suppress.py:*"}),
    "apl_post_neural_suppress_min_residual_db": ("APL_POST_NEURAL_SUPPRESS_MIN_RESIDUAL_DB", {"post_neural_suppress.py:*"}),
    "apl_reference_suppress": ("APL_REFERENCE_SUPPRESS", {"post_neural_suppress.py:*"}),
    "apl_reference_release_db": ("APL_REFERENCE_RELEASE_DB", {"post_neural_suppress.py:*"}),
    # The reference suppressor's gain upgrades.
    "suppress_cepstral_smoothing": ("SUPPRESS_CEPSTRAL_SMOOTHING", {"suppressor_gain.py:*"}),
    "suppress_omlsa_gain": ("SUPPRESS_OMLSA_GAIN", {"suppressor_gain.py:*"}),
    "suppress_masking_floor": ("SUPPRESS_MASKING_FLOOR", {"suppressor_gain.py:*"}),
    "reference_suppress_soft_guard": ("REFERENCE_SUPPRESS_SOFT_GUARD", {"suppressor_gain.py:*"}),
    "suppress_cepstral_soft_prior": ("SUPPRESS_CEPSTRAL_SOFT_PRIOR", {"suppressor_gain.py:*"}),
    "suppress_omlsa_soft_presence": ("SUPPRESS_OMLSA_SOFT_PRESENCE", {"suppressor_gain.py:*"}),
    "linear_air_gate": ("LINEAR_AIR_GATE", {"post_neural_suppress.py:*"}),
    "apl_neural_level_restore": ("APL_NEURAL_LEVEL_RESTORE", {"neural_level.py:*"}),
    # The burst ceiling after the polish.
    "apl_burst_ceiling": ("APL_BURST_CEILING", {"burst_ceiling.py:*"}),
    "apl_burst_ceiling_depth_db": ("APL_BURST_CEILING_DEPTH_DB", {"burst_ceiling.py:*"}),
    # processing's <module> reads are the re-exports at the end of the file.
    "enable_loudnorm": ("ENABLE_LOUDNORM", {"mastering.py:*", "processing.py:<module>"}),
    "loudnorm_target_lra": ("LOUDNORM_TARGET_LRA", {"mastering.py:*", "processing.py:<module>"}),
    "loudnorm_linear_fallback": ("LOUDNORM_LINEAR_FALLBACK", {"mastering.py:*"}),
    # The mux's limiter compensation and its rate; modules/mux_format.py runs only in the mux.
    "mux_limiter_latency_compensation": ("MUX_LIMITER_LATENCY_COMPENSATION", {"mastering.py:_limiter_filter"}),
    "mux_sample_rate": ("MUX_SAMPLE_RATE", {"mux_format.py:_keeps_source_rate"}),
    "preserve_original_audio_track": (
        "PRESERVE_ORIGINAL_AUDIO_TRACK",
        {"processing.py:_final_mix_output_command", "processing.py:_build_single_audio_mux_command", "tui/settings.py:<module>"},
    ),
    "dtw_resolution": ("DTW_RESOLUTION", {"sync.py:*"}),
    "sync_dtw_enable": ("SYNC_DTW_ENABLE", {"sync.py:*"}),
    "apl_music_bg_floor_db": ("APL_MUSIC_BG_FLOOR_DB", {"apl_stems.py:_background_pass"}),
    # The settings screen names a few keys to describe them; it renders nothing.
    # Two-pass reads its settings only in its own modules, around the renders, never inside one; batch_jobs reads
    # whether presets run only to size the parallel files; two_pass_stamps names the keys a render ignores.
    "two_pass_enable": (
        "TWO_PASS_ENABLE",
        {
            "two_pass.py:*",
            "batch_jobs.py:presets_enabled",
            "batch_jobs.py:concurrent_render_ram_gb",
            "batch_jobs.py:_cathar_repair_keyed",
            "tui/settings.py:<module>",
        },
    ),
    "two_pass_engine_per_scene": ("TWO_PASS_ENGINE_PER_SCENE", {"two_pass.py:*"}),
    "two_pass_engine_ear_pick": (
        "TWO_PASS_ENGINE_EAR_PICK",
        {"two_pass_disk.py:whole_tape_renders", "two_pass.py:*", "two_pass_stamps.py:<module>"},
    ),
    "two_pass_rule_damage_cathar": ("TWO_PASS_RULE_DAMAGE_CATHAR", {"two_pass.py:*"}),
    # The warped repair spans enter the strategy before the neural cache lookup.
    "two_pass_repair_events": ("TWO_PASS_REPAIR_EVENTS", {"two_pass.py:*", "two_pass_maps.py:warped_events"}),
    # The defect map reaches the chain only through the group strategy (keyed); the print source is post-neural.
    "two_pass_defect_repair": ("TWO_PASS_DEFECT_REPAIR", {"two_pass_maps.py:*", "two_pass_skip.py:*"}),
    "two_pass_repair_before_print": (
        "TWO_PASS_REPAIR_BEFORE_PRINT",
        {"event_repair.py:print_source", "two_pass_maps.py:*", "reference_suppress.py:_rbp_tags", "two_pass_skip.py:*"},
    ),
    "two_pass_whole_repair": ("TWO_PASS_WHOLE_REPAIR", {"two_pass_maps.py:*", "two_pass_skip.py:*"}),
    # The whole-file gate uses the hop to stitch the final partial row after rendering.
    "two_pass_hop_ms": ("TWO_PASS_HOP_MS", {"two_pass.py:*", "defect_map.py:settings_digest", "two_pass_whole_gate.py:stitch_groups"}),
    "two_pass_event_max_s": ("TWO_PASS_EVENT_MAX_S", {"two_pass.py:*"}),
    "two_pass_segmenter": ("TWO_PASS_SEGMENTER", {"two_pass.py:*"}),
    "two_pass_bocpd_lambda": ("TWO_PASS_BOCPD_LAMBDA", {"two_pass.py:*"}),
    "two_pass_pad_s": ("TWO_PASS_PAD_S", {"two_pass_switch.py:pad_samples"}),
    "two_pass_crossfade_s": ("TWO_PASS_CROSSFADE_S", {"two_pass_stitch.py:*", "two_pass_stamps.py:<module>"}),
    "two_pass_seam_fade": ("TWO_PASS_SEAM_FADE", {"two_pass_stitch.py:*", "two_pass_stamps.py:<module>"}),
    "two_pass_ear_pick_min_s": ("TWO_PASS_EAR_PICK_MIN_S", {"two_pass.py:*", "two_pass_stamps.py:<module>"}),
    "ear_judge_prefer_music": ("EAR_JUDGE_PREFER_MUSIC", {"two_pass.py:*", "two_pass_stamps.py:<module>"}),
    "two_pass_preset_min_s": ("TWO_PASS_PRESET_MIN_S", {"two_pass_group_presets.py:*", "two_pass_stamps.py:<module>"}),
    # preset_render.py names the module two_pass_presets, the same token as the key; it reads no setting.
    "two_pass_presets": (
        "TWO_PASS_PRESETS",
        {
            "two_pass_maps.py:_region_overrides",
            "two_pass_region.py:candidate_engine",
            "two_pass_group_presets.py:*",
            "two_pass_switch.py:_alternate_spec",
            "preset_render.py:main",
            "two_pass_stamps.py:<module>",
        },
    ),
    "two_pass_cluster_gate": ("TWO_PASS_CLUSTER_GATE", {"two_pass.py:*", "two_pass_stamps.py:<module>"}),
    "two_pass_judge_own_span": (
        "TWO_PASS_JUDGE_OWN_SPAN",
        {"two_pass.py:*", "two_pass_incumbent.py:*", "two_pass_cluster.py:*", "two_pass_stamps.py:<module>"},
    ),
    "two_pass_gate_tape_context": ("TWO_PASS_GATE_TAPE_CONTEXT", {"two_pass_gate_context.py:_on", "two_pass_stamps.py:<module>"}),
    "two_pass_gate_whole_file_check": (
        "TWO_PASS_GATE_WHOLE_FILE_CHECK",
        {"two_pass_whole_gate.py:*", "two_pass.py:_run_group_gates", "two_pass_stamps.py:<module>"},
    ),
    "two_pass_gate_whole_file_cumulative": (
        "TWO_PASS_GATE_WHOLE_FILE_CUMULATIVE",
        {"two_pass_whole_gate.py:*", "two_pass.py:_run_group_gates", "two_pass_stamps.py:<module>"},
    ),
    "two_pass_gate_strict": ("TWO_PASS_GATE_STRICT", {"ear/judge.py:*", "two_pass_whole_gate.py:_settles", "two_pass_stamps.py:<module>"}),
    "two_pass_gate_defects": (
        "TWO_PASS_GATE_DEFECTS",
        {"ear/defect_residual.py:enabled", "ear/judge.py:bound_trips", "ear/judge.py:_bound_jitter", "two_pass_stamps.py:<module>"},
    ),
    "two_pass_engine_candidate": (
        "TWO_PASS_ENGINE_CANDIDATE",
        {"two_pass_disk.py:whole_tape_renders", "two_pass.py:*", "two_pass_stamps.py:<module>"},
    ),
    "two_pass_concurrent_cathar": (
        "TWO_PASS_CONCURRENT_CATHAR",
        {"two_pass_concurrency.py:*", "batch_jobs.py:concurrent_render_ram_gb", "two_pass_stamps.py:<module>"},
    ),
    "two_pass_parallel": (
        "TWO_PASS_PARALLEL",
        {
            "two_pass_parallel.py:*",
            # Imports of the module of that name, not reads of the key.
            "ear/defect_residual.py:read_many",
            "ear/window_pool.py:_workers",
            "two_pass.py:*",
            "two_pass_switch.py:*",
            "two_pass_incumbent.py:*",
            "two_pass_cluster.py:judge_cluster",
            "two_pass_stamps.py:<module>",
        },
    ),
    "two_pass_candidates": (
        "TWO_PASS_CANDIDATES",
        {
            "two_pass_disk.py:whole_tape_renders",
            "two_pass_group_presets.py:*",
            "batch_jobs.py:presets_enabled",
            "two_pass_stamps.py:<module>",
        },
    ),
    "two_pass_search": ("TWO_PASS_SEARCH", {"two_pass.py:*", "batch_jobs.py:presets_enabled", "two_pass_stamps.py:<module>"}),
    "two_pass_search_knobs": ("TWO_PASS_SEARCH_KNOBS", {"two_pass_stamps.py:<module>"}),
    "two_pass_wow_correct": (
        "TWO_PASS_WOW_CORRECT",
        {"two_pass_maps.py:_planned_hiss_wants_map", "wow_correct.py:apply", "two_pass_maps.py:tape_warp", "two_pass.py:_one_scene_wow"},
    ),
    "two_pass_wow_hum_confirm": ("TWO_PASS_WOW_HUM_CONFIRM", {"wow_hum.py:second_opinion"}),
    # batch_jobs.separator_gb_per_hour reads it only to size a file's RAM (the switch may load VR models), never in a render.
    "two_pass_model_switch": (
        "TWO_PASS_MODEL_SWITCH",
        {"two_pass_switch.py:*", "batch_jobs.py:presets_enabled", "batch_jobs.py:separator_gb_per_hour", "two_pass_stamps.py:<module>"},
    ),
    "two_pass_region_select": (
        "TWO_PASS_REGION_SELECT",
        {
            "two_pass_disk.py:derived_versions",
            "two_pass_maps.py:_planned_hiss_wants_map",
            "two_pass_disk.py:whole_tape_renders",
            "two_pass.py:*",
            "two_pass_cluster.py:_too_short",
            "two_pass_whole_gate.py:_settles",
            "two_pass_maps.py:_region_overrides",
            "two_pass_region.py:*",
            "two_pass_switch.py:*",
            "batch_jobs.py:presets_enabled",
            "two_pass_stamps.py:<module>",
        },
    ),
    "two_pass_region_candidates": (
        "TWO_PASS_REGION_CANDIDATES",
        {"two_pass_region.py:*", "two_pass_stamps.py:<module>"},
    ),
    "two_pass_one_scene_regions": ("TWO_PASS_ONE_SCENE_REGIONS", {"two_pass_region.py:*", "two_pass_stamps.py:<module>"}),
    "two_pass_blend_ramp_s": ("TWO_PASS_BLEND_RAMP_S", {"two_pass_switch.py:*", "two_pass_stamps.py:<module>"}),
    # The tracked print and the control curves act in the reference suppressor and the pause fill, both after the
    # neural stage. Two-pass writes their timeline and stamps finished renders with the active cap revision.
    "two_pass_scene_suppress": (
        "TWO_PASS_SCENE_SUPPRESS",
        {"reference_suppress.py:_scene_timeline", "reference_suppress.py:_scene_tags", "two_pass_maps.py:<module>"},
    ),
    "two_pass_tracked_print": (
        "TWO_PASS_TRACKED_PRINT",
        {"two_pass_maps.py:*", "reference_suppress.py:*", "two_pass_stamps.py:_linear_cap_enabled"},
    ),
    "tracked_print_bounded": ("TRACKED_PRINT_BOUNDED", {"reference_suppress.py:*"}),
    "tracked_print_max_raise_db": ("TRACKED_PRINT_MAX_RAISE_DB", {"reference_suppress.py:*"}),
    "tracked_print_spp_max_hz": ("TRACKED_PRINT_SPP_MAX_HZ", {"reference_suppress.py:*"}),
    "two_pass_linear_hiss_cap": (
        "TWO_PASS_LINEAR_HISS_CAP",
        {"reference_suppress.py:*", "defect_map.py:*", "two_pass_stamps.py:_linear_cap_enabled"},
    ),
    "two_pass_linear_hiss_cap_hz": ("TWO_PASS_LINEAR_HISS_CAP_HZ", {"reference_suppress.py:*"}),
    "two_pass_control_curves": (
        "TWO_PASS_CONTROL_CURVES",
        {"two_pass_maps.py:*", "reference_suppress.py:*", "pause_floor.py:*", "two_pass_stamps.py:_curve_stamp"},
    ),
    # Pass 1 writes the defect map (two_pass_maps.write_defect_map) for event repair to read.
    "two_pass_defect_map": ("TWO_PASS_DEFECT_MAP", {"two_pass_maps.py:*"}),
    # model_switch.py (SKIPPED) turns it into presets while config.py normalises; two_pass_switch offers it.
    "two_pass_model_candidates": ("TWO_PASS_MODEL_CANDIDATES", {"two_pass_switch.py:*", "two_pass_stamps.py:<module>"}),
}

# processing and cathar's mode run the post-cache stages; the two post-neural hiss stages import the
# hiss-floor reading, itself a post-cache module. processing imports those two at start-up and
# calls them after the cached point; each returns at once unless its caller opted in. mux_format.py
# takes the codec table and the pipeline rate from mastering; it runs only in the mux.
POST_CACHE_IMPORTERS = {
    # Reads which fill the incumbent's finished render took.
    "two_pass_skip.py",
    "processing.py",
    "modes/cathar.py",
    "pause_floor.py",
    "post_neural_suppress.py",
    "neural_level.py",
    "mux_format.py",
    "burst_ceiling.py",
    "planned_hiss.py",
}


def _module_files():
    for path in sorted(MODULES.rglob("*.py")):
        name = path.relative_to(MODULES).as_posix()
        if name not in SKIPPED:
            yield name, ast.parse(path.read_text(encoding="utf-8"))


class _Reads(ast.NodeVisitor):
    """Every load of a watched name, attribute or string, with the qualified function it sits in."""

    def __init__(self, module, watched):
        self.module, self.watched, self.stack, self.found = module, watched, [], []

    def _scope(self, node):
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _scope

    def _hit(self, token):
        if token in self.watched:
            self.found.append((self.watched[token], f"{self.module}:{'.'.join(self.stack) or '<module>'}"))

    def visit_Name(self, node):
        self._hit(node.id)

    def visit_Attribute(self, node):
        self._hit(node.attr)
        self.generic_visit(node)

    def visit_Constant(self, node):
        if isinstance(node.value, str):
            self._hit(node.value)


def _all_reads():
    watched = {constant: key for key, (constant, _sites) in READ_SITES.items()}
    watched.update({key: key for key in READ_SITES})
    reads = []
    for module, tree in _module_files():
        visitor = _Reads(module, watched)
        visitor.visit(tree)
        reads.extend(visitor.found)
    return reads


def _allowed(site, sites):
    module = site.split(":", 1)[0]
    return site in sites or f"{module}:{WHOLE}" in sites


def test_the_table_is_the_allowlist():
    assert set(READ_SITES) == set(stage_cache_key.POST_NEURAL_CONFIG_KEYS)


def test_each_constant_is_the_one_config_reads_its_key_into():
    text = (MODULES / "config.py").read_text(encoding="utf-8")
    for key, (constant, _sites) in READ_SITES.items():
        assert re.search(rf'^{constant} = .*CONFIG(\.get\(|\[)"{key}"', text, re.M), (key, constant)


def test_every_read_of_an_allowlisted_key_is_at_a_listed_site():
    stray = [(key, site) for key, site in _all_reads() if not _allowed(site, READ_SITES[key][1])]
    assert not stray


def _sites_reading(found, key, module):
    return {site for read_key, site in found if read_key == key and site.startswith(f"{module}:")}


def _still_read(found, key, site):
    """Whether a listed site still reads its key: the function itself, or any part of a whole-module site."""
    module, function = site.split(":", 1)
    hits = _sites_reading(found, key, module)
    return bool(hits) if function == WHOLE else site in hits


def test_every_listed_site_still_reads_its_key():
    """A row whose read moved or went away is stale: the table must follow the code."""
    found = set(_all_reads())
    stale = [(key, site) for key, (_constant, sites) in READ_SITES.items() for site in sites if not _still_read(found, key, site)]
    assert not stale


def _import_names(node):
    """What one import brings in: each name, and for `from X import`, X's last part.

    The ear's package (`modules/ear/`) is not a sibling: its `hiss_floor` is the harness reading, not the post-cache
    stage of the same name, so an import from it brings in no sibling module.
    """
    if _from_ear(node):
        return []
    names = [alias.name.rsplit(".", 1)[-1] for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.module:
        names.append(node.module.rsplit(".", 1)[-1])
    return names


def _from_ear(node):
    """True when `node` imports from the ear's package (`modules.ear`)."""
    return isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[:2] == ["modules", "ear"]


def _imported_modules(tree):
    """The sibling module names a module imports, relative imports resolved to bare names."""
    imports = (node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom)))
    return {name for node in imports for name in _import_names(node)}


def test_the_post_cache_modules_are_imported_only_where_they_run_after_the_cached_point():
    post = {Path(name).stem for name in stage_cache_key.POST_CACHE_MODULES}
    importers = {module for module, tree in _module_files() if post & _imported_modules(tree)}
    entry = ast.parse((MODULES.parent / "restore_audio_hybrid.py").read_text(encoding="utf-8"))
    assert (importers <= POST_CACHE_IMPORTERS, post & _imported_modules(entry)) == (True, set())


def _names_assets(node):
    """A string naming the `assets` folder, alone or as one part of a path."""
    return isinstance(node, ast.Constant) and isinstance(node.value, str) and "assets" in re.split(r"[\\/]", node.value)


def test_the_blend_weights_are_the_only_asset_a_module_reads():
    readers = {module for module, tree in _module_files() if any(_names_assets(node) for node in ast.walk(tree))}
    # The ear's listener calibration reads the verdict ledger (assets/quality_calibration) for the critical playback
    # level; pass 1 reads it before the cached point and its settings reach the key through the strategy.
    assert readers == {"blend_weights.py", "ear/ledger.py", "ear/playback_calibration.py"}


def test_the_tracked_print_and_the_curves_replay_the_cached_neural_output():
    """Both act only after the neural stage (review finding 17): toggling them, or the curves' table, keeps the key."""
    base = {"two_pass_tracked_print": False, "two_pass_control_curves": False, "two_pass_control_table": "", "mode": "auto"}
    moved = {**base, "two_pass_tracked_print": True, "two_pass_control_curves": True, "two_pass_control_table": "speech.faint noise_bias=1"}
    capped = {**moved, "two_pass_linear_hiss_cap": True, "two_pass_linear_hiss_cap_hz": 12000.0}
    assert stage_cache_key.config_identity(base) == stage_cache_key.config_identity(moved) == {"mode": "auto"}
    assert stage_cache_key.config_identity(capped) == stage_cache_key.config_identity(moved)
