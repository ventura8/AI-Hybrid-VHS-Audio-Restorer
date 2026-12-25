"""v1.5.1's own config.yaml, kept by a user across the upgrade, and what a blank or invalid candidate list reads as."""

from pathlib import Path

import pytest
import yaml

from modules import two_pass_presets as presets
from tests.unit.two_pass_fakes import load_child_config

V151 = Path(__file__).parent.parent / "fixtures" / "config_v1.5.1.yaml"
PLANNED = ["planned_hiss_light", "planned_hiss", "planned_hiss_deep", "planned_apl", "planned_cathar"]
PRESETS = {"planned_apl", "planned_cathar"}


def _loaded(tmp_path, monkeypatch, changes=None, dropped=()):
    """v1.5.1's file with `changes` set and `dropped` keys removed, as v1.5.2 loads it."""
    settings = {**yaml.safe_load(V151.read_text(encoding="utf-8")), **(changes or {})}
    path = tmp_path / "old.yaml"
    path.write_text(yaml.safe_dump({key: value for key, value in settings.items() if key not in dropped}), encoding="utf-8")
    return load_child_config(monkeypatch, path)


def test_the_file_as_it_stands_keeps_v151s_two_pass(monkeypatch):
    loaded = load_child_config(monkeypatch, V151)
    assert loaded.TWO_PASS_REGION_SELECT is False
    assert (loaded.TWO_PASS_GATE_STRICT, loaded.TWO_PASS_GATE_DEFECTS) == (False, False)
    assert (loaded.TWO_PASS_GATE_TAPE_CONTEXT, loaded.TWO_PASS_JUDGE_OWN_SPAN) == (False, False)
    assert (loaded.TWO_PASS_ENGINE_CANDIDATE, loaded.TWO_PASS_ENGINE_EAR_PICK) == (True, True)


def test_the_file_as_it_stands_still_knows_the_planned_presets(monkeypatch):
    loaded = load_child_config(monkeypatch, V151)
    assert PRESETS <= set(loaded.TWO_PASS_PRESETS)
    assert loaded.TWO_PASS_PRESETS["planned_apl"] == presets.DEFAULT_PRESETS["planned_apl"]


def test_turning_region_select_on_and_dropping_the_list_gives_the_planned_two_pass(tmp_path, monkeypatch):
    loaded = _loaded(tmp_path, monkeypatch, {"two_pass_region_select": True}, ("two_pass_region_candidates",))
    assert loaded.TWO_PASS_REGION_CANDIDATES == PLANNED
    assert (loaded.TWO_PASS_GATE_STRICT, loaded.TWO_PASS_GATE_DEFECTS) == (True, True)


def test_the_planned_names_resolve_in_the_old_file(tmp_path, monkeypatch):
    changes = {"two_pass_region_select": True, "two_pass_region_candidates": PLANNED}
    assert _loaded(tmp_path, monkeypatch, changes).TWO_PASS_REGION_CANDIDATES == PLANNED


@pytest.mark.parametrize("named", presets.GATE_KEYS)
def test_a_named_gate_key_keeps_the_shipped_gate_defaults(tmp_path, monkeypatch, named):
    loaded = _loaded(tmp_path, monkeypatch, {named: True})
    assert (loaded.TWO_PASS_GATE_STRICT, loaded.TWO_PASS_GATE_DEFECTS) == (True, True)


def test_a_quoted_false_counts_as_off(tmp_path, monkeypatch):
    loaded = _loaded(tmp_path, monkeypatch, {"two_pass_region_select": "false"})
    assert loaded.TWO_PASS_GATE_STRICT is False


def test_a_users_preset_goes_over_the_shipped_one_by_name():
    row = {"engine": "cathar", "overrides": {"cathar_alpha": 1.75}}
    table = presets.normalize_presets({"cathar_final": row, "mine": row}, {"cathar_alpha"})
    assert table == {**presets.DEFAULT_PRESETS, "cathar_final": row, "mine": row}


@pytest.mark.parametrize("raw", ["planned_apl", 5, {"planned_apl": True}, ["nope"], [{"a": 1}]])
def test_an_invalid_candidate_list_reads_as_the_shipped_one(raw, capsys):
    assert presets.normalize_region_candidates(raw, presets.DEFAULT_PRESETS) == PLANNED
    assert "falling back to planned_hiss_light, planned_hiss, planned_hiss_deep, planned_apl, planned_cathar" in capsys.readouterr().out


def test_a_blank_candidate_list_reads_as_the_shipped_one_and_an_empty_one_as_none(tmp_path, monkeypatch):
    on = {"two_pass_region_select": True}
    assert _loaded(tmp_path, monkeypatch, {**on, "two_pass_region_candidates": None}).TWO_PASS_REGION_CANDIDATES == PLANNED
    monkeypatch.undo()
    assert _loaded(tmp_path, monkeypatch, {**on, "two_pass_region_candidates": []}).TWO_PASS_REGION_CANDIDATES == []
