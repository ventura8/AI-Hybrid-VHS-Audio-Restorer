"""The two-pass settings: bools parsed like every typed key, known to the tuner, outside the render digest and the
stage-cache key, and the cluster gate's log naming its reasons (v1.5.1 audit)."""

from unittest.mock import MagicMock, patch

import pytest

from modules import config as cfg
from modules import stage_cache_key as cache_key
from modules import two_pass, two_pass_cluster, two_pass_stamps
from modules.ear import judge
from scripts import tune_restoration

GATE_BOOLS = {
    "two_pass_cluster_gate": False,
    "two_pass_judge_own_span": True,
    "two_pass_gate_whole_file_check": False,
    "two_pass_gate_whole_file_cumulative": False,
    "two_pass_gate_defects": True,
    "two_pass_engine_candidate": False,
}
GATE_KEYS = ("two_pass_preset_min_s", *GATE_BOOLS)


def _loaded(user):
    mock_yaml = MagicMock()
    mock_yaml.safe_load.return_value = user
    with (
        patch("modules.config.Path.exists", return_value=True),
        patch.object(cfg, "yaml", mock_yaml),
        patch("builtins.open", MagicMock()),
        patch("builtins.print"),
    ):
        conf, _source = cfg.load_config()
    return conf


@pytest.mark.parametrize("key", list(GATE_BOOLS))
@pytest.mark.parametrize(("raw", "expected"), [("false", False), ("off", False), ("true", True), ("yes", True)])
def test_a_quoted_bool_means_what_it_says(key, raw, expected):
    assert _loaded({key: raw})[key] is expected


def test_the_defaults_resolve_from_the_bool_table():
    assert dict(cfg._BOOL_CONFIG_FIELDS) | GATE_BOOLS == dict(cfg._BOOL_CONFIG_FIELDS)


def test_the_tuner_knows_the_gate_switches_and_the_seam_fade():
    fields = tune_restoration.known_config_fields()
    assert all(fields[key][0] is bool for key in GATE_BOOLS)
    assert fields["two_pass_seam_fade"][0] == {"linear", "adaptive"}
    assert not tune_restoration.validate_overrides({"two_pass_seam_fade": "adaptive", "two_pass_cluster_gate": True})
    assert tune_restoration.validate_overrides({"two_pass_seam_fade": "cosine"})


def test_the_gate_settings_do_not_move_the_render_digest(monkeypatch):
    held = two_pass.config_digest()
    for key in GATE_KEYS:
        monkeypatch.setitem(cfg.CONFIG, key, "changed")
    assert set(GATE_KEYS) <= set(two_pass_stamps.NON_RENDER_KEYS)
    assert two_pass.config_digest() == held


# Pass 1's defect-map repairs run inside the cached stage (apl_chain.defect_repairs, ahead of the surgical notch): with
# the same input and strategy they move its output, so they stay in the key.
# cathar's repair ahead of APL's chain (`two_pass_cathar_repair_for_apl`) moves the neural input the same way.
CACHED_STAGE_KEYS = {
    "two_pass_buzz_repair",
    "two_pass_buzz_template",
    "two_pass_hum_subtract",
    "two_pass_notch_spans",
    "two_pass_cathar_repair_for_apl",
    "two_pass_repair_audible_only",
    "two_pass_gap_similarity",
    "two_pass_verified_repair",
}


def test_every_two_pass_key_stays_out_of_the_stage_cache_key():
    keys = set(filter(lambda key: key.startswith("two_pass_"), cfg.CONFIG)) - CACHED_STAGE_KEYS
    changed = {**cfg.CONFIG, **dict.fromkeys(keys, "changed")}
    assert keys <= cache_key.POST_NEURAL_CONFIG_KEYS
    assert cache_key.config_identity(changed) == cache_key.config_identity(cfg.CONFIG)


def test_the_defect_map_repair_keys_stay_in_the_stage_cache_key():
    """A repair key moves the neural stage's input, so a cached neural output must miss when it changes."""
    assert CACHED_STAGE_KEYS <= set(cfg.CONFIG)
    assert not CACHED_STAGE_KEYS & cache_key.POST_NEURAL_CONFIG_KEYS
    changed = {**cfg.CONFIG, **dict.fromkeys(CACHED_STAGE_KEYS, True)}
    assert cache_key.config_identity(changed) != cache_key.config_identity(cfg.CONFIG)


def test_the_cluster_gate_logs_why_a_candidate_lost():
    pump = "hiss_pump_db.output.median"
    held = judge.Verdict({pump: 1.0}, [], 5.0, 1.0)
    verdicts = {"cathar": judge.Verdict({pump: 9.0}, [], 2.0, 1.0)}
    member = MagicMock()
    member.seconds.return_value = 10.0
    with patch.object(two_pass_cluster, "log_msg") as log:
        two_pass_cluster._log([member], 8000, ("incumbent", {}, {}), held, verdicts)
    assert "cathar 2.00 moved hiss_pump_db" in log.call_args.args[0]


def test_verified_repair_is_a_render_key_that_moves_the_digest(monkeypatch):
    """The planned candidates repair the source, so the key stays in the digest and the stage-cache key."""
    held = two_pass.config_digest()
    monkeypatch.setitem(cfg.CONFIG, "two_pass_verified_repair", True)
    assert "two_pass_verified_repair" not in two_pass_stamps.NON_RENDER_KEYS
    assert two_pass.config_digest() != held


def test_keys_that_never_change_a_render_leave_the_digest_alone():
    """The final stitch is rewritten on every run (crossfade); the ear pick and the model candidates choose among
    renders stamped in folders of their own."""
    keys = ("two_pass_crossfade_s", "two_pass_engine_ear_pick", "two_pass_ear_pick_min_s", "two_pass_model_candidates")
    assert set(keys) <= set(two_pass_stamps.NON_RENDER_KEYS)
    assert "ear_listener" not in two_pass_stamps.NON_RENDER_KEYS
