"""The confirmation driver's single switches (`--feature`) and machine halves (`--split`)."""

import os

import pytest
import yaml

from modules import config
from scripts import confirm_presets_feature as feature
from scripts import confirm_two_pass_presets as driver

CONFIG = "a: 1\ntwo_pass_candidates: []\nlisty:\n  - x\n  - y\n\n# next\nb: 2\n"
KNOWN = {"a", "b", "listy", "two_pass_candidates", "flag"}


def test_spec_parses_bare_and_yaml_values():
    assert feature.parse_spec("flag") == ("flag", True)
    assert feature.parse_spec("listy=[m1, m2]") == ("listy", ["m1", "m2"])
    assert feature.parse_spec("a=0.5") == ("a", 0.5)
    assert feature.parse_spec("a=false") == ("a", False)
    with pytest.raises(SystemExit, match="no key"):
        feature.parse_spec("=1")


def test_unknown_key_fails_fast():
    with pytest.raises(SystemExit, match="no key nope"):
        feature.Features(["flag", "nope"], known=KNOWN)


def test_known_keys_are_config_py_defaults_only(monkeypatch):
    monkeypatch.delenv(config.CONFIG_ENV, raising=False)
    keys = feature.known_keys()
    assert {"two_pass_candidates", "two_pass_search", "process_mode"} <= keys
    assert config.CONFIG_ENV not in os.environ
    monkeypatch.setenv(config.CONFIG_ENV, "kept")
    feature.known_keys()
    assert os.environ[config.CONFIG_ENV] == "kept"
    assert feature.Features(["two_pass_search"]).overrides() == {"two_pass_search": True}


def test_apply_replaces_entries_and_reads_back():
    feats = feature.Features(["flag", "listy=[z]", "a=3"], known=KNOWN)
    text = feature.apply(CONFIG, feats)
    loaded = yaml.safe_load(text)
    assert loaded == {"a": 3, "b": 2, "two_pass_candidates": [], "listy": ["z"], "flag": True}
    assert "# next" in text
    assert (text.count("listy:"), feature.apply(CONFIG, feature.Features())) == (1, CONFIG)
    assert yaml.safe_load(feature.apply(CONFIG, feature.Features(["flag"], known=KNOWN)))["flag"] is True


def test_apply_refuses_a_value_that_does_not_read_back(monkeypatch):
    monkeypatch.setattr(feature.yaml, "safe_load", lambda text: {})
    with pytest.raises(SystemExit, match="read back"):
        feature.apply(CONFIG, feature.Features(["flag"], known=KNOWN))


def test_tag_names_the_features_and_differs_between_them():
    assert feature.Features().tag() == ""
    one, two = feature.Features(["flag"], known=KNOWN), feature.Features(["a=2"], known=KNOWN)
    assert one.tag().startswith("feat-flag-")
    assert one.tag() != two.tag()
    assert feature.Features(["flag", "a=2"], known=KNOWN).tag().startswith("feat-flag+1-")


def test_halves_are_disjoint_and_cover_the_set():
    names = [f"clip{i}" for i in range(40)]
    laptop, desktop = feature.half(names, "laptop"), feature.half(names, "desktop")
    assert (bool(set(laptop).isdisjoint(desktop)), sorted(laptop + desktop), (len(laptop) > 0)) == (True, sorted(names), True)
    assert len(desktop) > 0
    assert feature.half(names, None) == names


def test_halves_of_rows_follow_their_names():
    names = [f"clip{i}" for i in range(40)]
    laptop = feature.half(names, "laptop")
    rows = [{"excerpt": f"{n}.wav"} for n in names]
    assert [r["excerpt"][:-4] for r in feature.half(rows, "laptop", lambda r: r["excerpt"][:-4])] == laptop


def test_driver_carries_features_into_config_grid_and_folder(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text(CONFIG, encoding="utf-8")
    monkeypatch.setattr(feature, "known_keys", lambda: KNOWN)
    args = driver.parse_args(["--feature", "flag", "--split", "desktop", "--incumbent-repo", str(tmp_path), "--work-root", str(tmp_path)])
    ctx = driver.Context(args)
    ctx.candidate = tmp_path
    assert (
        ctx.split,
        (yaml.safe_load(driver.candidate_config(ctx, []))["flag"] is True),
        ("flag" not in yaml.safe_load(driver.config_text(tmp_path))),
    ) == ("desktop", True, True)
    grid_dir = tmp_path / "scripts" / "tune_grids"
    grid_dir.mkdir(parents=True)
    (grid_dir / "gold_v4.yaml").write_text("variants: {}\n", encoding="utf-8")
    grid = yaml.safe_load(driver.grid_file(ctx, tmp_path, "rv2_presets", []).read_text(encoding="utf-8"))
    assert grid["variants"]["auto"]["rv2_presets"] == {"two_pass_candidates": [], "flag": True}
    tag, out = driver.out_folder(tmp_path, [], False, driver.settings_tag(ctx))
    assert tag.startswith("none_feat-flag-")
    assert out.name == tag
    with pytest.raises(SystemExit):
        driver.parse_args(["--split", "tablet"])


V151_KEYS = (
    "two_pass_wow_correct suppress_cepstral_smoothing suppress_omlsa_gain suppress_masking_floor two_pass_model_switch "
    "two_pass_region_select two_pass_region_candidates two_pass_blend_ramp_s two_pass_tracked_print "
    "two_pass_control_curves two_pass_defect_repair two_pass_repair_before_print two_pass_defect_map "
    "neural_model_switch two_pass_model_candidates dfn_atten_lim_db two_pass_buzz_repair two_pass_buzz_template "
    "two_pass_hum_subtract reference_suppress_soft_guard"
).split()


def test_every_v1_5_1_key_is_a_feature_the_check_accepts():
    """The unknown-key check reads modules/config.py at run time: every key the v1.5.1 branches added passes it."""
    assert not set(V151_KEYS) - feature.known_keys()
