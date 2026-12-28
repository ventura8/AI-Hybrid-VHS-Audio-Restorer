"""The confirmation driver's one-scene skip follows `two_pass_one_scene_regions`: with it on nothing is skipped."""

import json

import pytest

from scripts import confirm_presets_inputs as inputs_mode
from tests.unit.confirm_presets_fakes import build_world, run_driver

ON = "two_pass_one_scene_regions: true\n"


@pytest.mark.parametrize(
    "text, missing, want",
    [
        ("{}", True, True),
        ("{}", False, False),
        (ON, False, True),
        ("two_pass_one_scene_regions: 'off'\n", True, False),
        (ON + "two_pass_region_select: false\n", True, False),
        (ON + "two_pass_enable: false\n", True, False),
        (ON + "two_pass_region_candidates: []\n", True, False),
        (ON + "two_pass_region_candidates:\n", True, True),
    ],
)
def test_the_key_is_read_with_the_switches_it_needs(text, missing, want):
    assert inputs_mode.one_scene_regions(text, missing) is want


def test_either_side_is_enough():
    off = "two_pass_one_scene_regions: false\n"
    assert inputs_mode.every_input_needed(ON, off)
    assert inputs_mode.every_input_needed(off, ON)
    assert not inputs_mode.every_input_needed(off, "{}")


def test_the_shipped_configuration_renders_every_input():
    from scripts import confirm_two_pass_presets as driver

    assert inputs_mode.every_input_needed((driver.REPO / "config.yaml").read_text(encoding="utf-8"), "{}")


def test_with_the_key_on_no_input_is_counted_identical_unseen(tmp_path, monkeypatch):
    world = build_world(tmp_path)
    config = world["incumbent"] / "config.yaml"
    config.write_text(config.read_text(encoding="utf-8").replace("regions: false", "regions: true"), encoding="utf-8")
    run_driver(world, monkeypatch, ["--steps", "ia"])
    out = world["work"] / "apl_v10"
    assert inputs_mode.read(out) == {"ia": "all"}
    assert not list(out.glob("*_skip_proof.json"))
    assert json.loads((out / "ia_summary.json").read_text(encoding="utf-8"))["expected"] == 2
    assert "every input is rendered on both sides" in (world["work"] / "confirm.log").read_text(encoding="utf-8")


def test_the_feature_switch_brings_the_skip_back(tmp_path, monkeypatch):
    world = build_world(tmp_path)
    run_driver(world, monkeypatch, ["--steps", "ia", "--feature", "two_pass_one_scene_regions=false"])
    assert len(list(world["work"].glob("*/ia_skip_proof.json"))) == 1
