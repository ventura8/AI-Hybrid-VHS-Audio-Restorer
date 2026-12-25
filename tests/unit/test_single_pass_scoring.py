"""The settings sweep and the fixture validator score with two-pass off, so no planned version hides their setting."""

import sys
from types import SimpleNamespace

import pytest

from modules import config as cfg
from modules import two_pass
from scripts import ia_benchmark_common, measure_tradeoff, score_reference, sweep_denoise_settings, validate_fixture_realism


@pytest.fixture(autouse=True)
def _two_pass_on(monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_ENABLE", True)
    monkeypatch.setitem(cfg.CONFIG, "two_pass_enable", True)


@pytest.mark.parametrize("wanted", [True, False])
def test_the_switch_turns_two_pass_off_for_this_process(wanted):
    ia_benchmark_common.apply_single_pass(wanted)
    assert two_pass.wanted("auto_pure_linear") is not wanted
    assert cfg.CONFIG["two_pass_enable"] is not wanted


@pytest.mark.parametrize("scorer, load", [(score_reference, "_load_manifest"), (measure_tradeoff, "_mode_results")])
def test_each_scorer_applies_it_before_a_render(tmp_path, monkeypatch, scorer, load):
    catalog = tmp_path / "catalog.json"
    catalog.write_text("[]", encoding="utf-8")
    where = ["--catalog", str(catalog)] if scorer is measure_tradeoff else []
    seen = []

    def stop(_args):
        seen.append(two_pass.wanted("auto_pure_linear"))
        raise SystemExit

    monkeypatch.setattr(scorer, load, stop)
    monkeypatch.setattr(scorer, "get_gpu_name", lambda: "none")
    monkeypatch.setattr(sys, "argv", ["scorer", "--single-pass", *where])
    with pytest.raises(SystemExit):
        scorer.main()
    assert seen == [False]


def _commands(monkeypatch, module):
    ran = []
    monkeypatch.setattr(sweep_denoise_settings, "_fresh_interpreter", lambda: (["python"], {}))
    monkeypatch.setattr(module.subprocess, "run", lambda command, **_kw: ran.append(command) or SimpleNamespace(returncode=1))
    return ran


def test_the_sweep_asks_for_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ran = _commands(monkeypatch, sweep_denoise_settings)
    sweep_denoise_settings._run("current", 2)
    assert "--single-pass" in ran[0]


def test_the_validator_asks_for_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "fixtures").mkdir()
    ran = _commands(monkeypatch, validate_fixture_realism)
    assert not validate_fixture_realism._score("current", tmp_path / "fixtures", ["hiss"], 1, tmp_path)
    assert "--single-pass" in ran[0]
