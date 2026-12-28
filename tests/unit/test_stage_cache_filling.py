"""The stage cache the two-pass incumbent fills for its candidates' children (`stage_cache.filling`)."""

import pytest

from modules import stage_cache, two_pass_switch


def test_the_block_names_the_cache_unless_the_environment_does(tmp_path, monkeypatch):
    monkeypatch.delenv(stage_cache.ENV_VAR, raising=False)
    with stage_cache.filling(tmp_path / "here"):
        assert stage_cache.directory() == (tmp_path / "here").resolve()
        monkeypatch.setenv(stage_cache.ENV_VAR, str(tmp_path / "named"))
        assert stage_cache.directory() == tmp_path / "named"
        monkeypatch.delenv(stage_cache.ENV_VAR)
    with stage_cache.filling(None):
        assert stage_cache.directory() is None
    assert stage_cache.directory() is None


@pytest.mark.parametrize(
    "engine, overrides, on, fills",
    [
        ("auto_pure_linear", {"pause_floor_hf_cut_db": 14.9}, True, True),
        ("auto_pure_linear", {"pause_floor_hf_cut_db": 14.9}, False, False),
        ("auto_pure_linear", {"apl_neural_model": "other"}, True, False),
        ("auto_pure_linear", {}, True, False),
        ("cathar", {"pause_floor_hf_cut_db": 14.9}, True, False),
    ],
)
def test_only_a_candidate_that_differs_after_the_neural_stage_fills_it(tmp_path, monkeypatch, engine, overrides, on, fills):
    monkeypatch.setattr(two_pass_switch, "region_select_on", lambda: on)
    monkeypatch.setattr(two_pass_switch, "region_candidates", lambda: ("one",))
    monkeypatch.setattr(two_pass_switch, "_alternate_spec", lambda _name: ("auto_pure_linear", overrides))
    assert two_pass_switch.replayed_from(tmp_path, engine) == (tmp_path / "stage_cache" if fills else None)
