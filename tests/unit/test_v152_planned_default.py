"""v1.5.2's defaults: the planned whole-tape candidates, chosen by region behind the strict gate."""

from pathlib import Path

import pytest
import yaml

from modules import config
from modules import two_pass_maps as maps

PLANNED = {
    "two_pass_region_select": True,
    "two_pass_region_candidates": ["planned_apl", "planned_cathar"],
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


def test_every_planned_candidate_is_a_known_preset():
    assert set(config.TWO_PASS_REGION_CANDIDATES) <= set(config.TWO_PASS_PRESETS)


def test_pass_one_writes_the_defect_map_by_default(monkeypatch):
    monkeypatch.setattr(maps.defect_map, "defect_map_for", lambda *_args: "map")
    assert maps.write_defect_map("tape", "work", None) == "map"
