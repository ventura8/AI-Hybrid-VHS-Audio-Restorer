"""v1.5.2's defaults: the planned whole-tape candidates, chosen by region behind the strict gate."""

from pathlib import Path

import pytest
import yaml

from modules import config
from modules import two_pass_maps as maps
from modules import two_pass_presets as presets
from tests.unit.two_pass_fakes import load_child_config

PLANNED = {
    "two_pass_region_select": True,
    "two_pass_region_candidates": ["planned_hiss_light", "planned_hiss", "planned_hiss_deep", "planned_apl", "planned_cathar"],
    "two_pass_one_scene_regions": True,
    "two_pass_gate_strict": True,
    "two_pass_gate_defects": True,
    "two_pass_engine_candidate": False,
    "two_pass_engine_ear_pick": False,
}


@pytest.mark.parametrize("key", list(PLANNED))
def test_the_module_default_is_the_planned_two_pass(key):
    assert getattr(config, key.upper()) == PLANNED[key]


def test_the_shipped_file_states_the_same_defaults():
    shipped = yaml.safe_load((Path(config.__file__).parent.parent / "config.yaml").read_text(encoding="utf-8"))
    assert {key: shipped[key] for key in PLANNED} == PLANNED
    assert shipped["two_pass_enable"] is True


def _known(loaded):
    """Every name a candidate list may hold beside the engines."""
    return set(loaded.TWO_PASS_PRESETS) | set(presets.DERIVED_CANDIDATES)


def test_every_planned_candidate_is_a_known_version():
    assert set(config.TWO_PASS_REGION_CANDIDATES) <= _known(config)


def test_the_planned_apl_render_moves_hiss_settings_only():
    row = config.TWO_PASS_PRESETS["planned_apl"]
    assert row == {"engine": "auto_pure_linear", "overrides": {"pause_floor_hf_cut_db": 14.9}}


def test_the_shipped_file_states_the_shipped_presets():
    shipped = yaml.safe_load((Path(config.__file__).parent.parent / "config.yaml").read_text(encoding="utf-8"))
    for name in ("planned_apl", "planned_cathar"):
        assert shipped["two_pass_presets"][name] == presets.DEFAULT_PRESETS[name]


def test_pass_one_writes_the_defect_map_by_default(monkeypatch):
    monkeypatch.setattr(maps.defect_map, "defect_map_for", lambda *_args: "map")
    assert maps.write_defect_map("tape", "work", None) == "map"


def _copied_config(monkeypatch, path, settings):
    """The settings a user's copied `config.yaml` holding `settings` loads as."""
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    return load_child_config(monkeypatch, path)


# What v1.5.1's own config.yaml writes out: its preset table has no planned version.
COPIED_V151 = {
    "two_pass_region_select": False,
    "two_pass_region_candidates": ["auto_pure_linear", "cathar"],
    "two_pass_presets": {"apl_v10": {"engine": "auto_pure_linear", "overrides": {"pause_floor_fill_db": 24.0}}},
    "two_pass_engine_candidate": True,
    "two_pass_engine_ear_pick": True,
}


def test_a_config_copied_from_v151_keeps_the_planned_two_pass_off(tmp_path, monkeypatch):
    loaded = _copied_config(monkeypatch, tmp_path / "old.yaml", COPIED_V151)
    assert loaded.TWO_PASS_REGION_SELECT is False
    assert loaded.TWO_PASS_REGION_CANDIDATES == ["auto_pure_linear", "cathar"]


def test_dropping_the_three_entries_turns_it_on(tmp_path, monkeypatch):
    kept = {key: COPIED_V151[key] for key in ("two_pass_engine_candidate", "two_pass_engine_ear_pick")}
    loaded = _copied_config(monkeypatch, tmp_path / "old.yaml", kept)
    assert loaded.TWO_PASS_REGION_SELECT is True
    assert loaded.TWO_PASS_REGION_CANDIDATES == PLANNED["two_pass_region_candidates"]
    assert set(loaded.TWO_PASS_REGION_CANDIDATES) <= _known(loaded)


def test_the_old_preset_table_does_not_hide_the_planned_versions(tmp_path, monkeypatch):
    settings = {key: value for key, value in COPIED_V151.items() if key != "two_pass_region_candidates"}
    loaded = _copied_config(monkeypatch, tmp_path / "old.yaml", {**settings, "two_pass_region_select": True})
    assert loaded.TWO_PASS_REGION_CANDIDATES == PLANNED["two_pass_region_candidates"]
    assert set(loaded.TWO_PASS_REGION_CANDIDATES) <= _known(loaded)
