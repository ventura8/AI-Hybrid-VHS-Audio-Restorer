"""Shared fixtures for the unit tests."""

import pytest

from modules import config

GROUP_ENGINE_SWITCHES = {
    "TWO_PASS_JUDGE_OWN_SPAN": False,
    "TWO_PASS_GATE_TAPE_CONTEXT": False,
    "TWO_PASS_REGION_SELECT": False,
    "TWO_PASS_REGION_CANDIDATES": ["auto_pure_linear", "cathar"],
    "TWO_PASS_GATE_STRICT": False,
    "TWO_PASS_GATE_DEFECTS": False,
    "TWO_PASS_ENGINE_CANDIDATE": True,
    "TWO_PASS_ENGINE_EAR_PICK": True,
}


@pytest.fixture
def group_engines(monkeypatch):
    """v1.5.1's switches: each group rendered as its own section, no whole-tape planned candidate. A test of that path
    names it, or the shipped defaults would start real child renders."""
    for name, value in GROUP_ENGINE_SWITCHES.items():
        monkeypatch.setattr(config, name, value)
