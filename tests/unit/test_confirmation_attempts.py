"""Attempt boundaries, source identities and restricted runs in the confirmation driver."""

import json
import os

import pytest

from modules.ear.audio_io import file_key
from scripts import confirm_presets_inputs as inputs
from scripts import confirm_two_pass_presets as driver
from scripts import report_two_pass_confirmation as report
from tests.unit.confirm_presets_fakes import build_world
from tests.unit.test_confirm_presets_search_holdout import _holdout_world
from tests.unit.test_confirm_two_pass_presets_run import _ctx, _joined_root, _machine
from tests.unit.test_report_two_pass_confirmation import _clean_run, _ships


@pytest.fixture(name="screen")
def _screen(tmp_path, monkeypatch):
    world = build_world(tmp_path)
    _machine(monkeypatch, world)
    return _ctx(world)


def _fail_after_outputs(monkeypatch, log_name):
    original = driver.run

    def run(ctx, cmd, cwd, out, **kwargs):
        code = original(ctx, cmd, cwd, out, **kwargs)
        return 1 if out.name == log_name else code

    monkeypatch.setattr(driver, "run", run)


@pytest.mark.parametrize("kind", ["rv2", "rv2joined"])
@pytest.mark.parametrize("label", ["S", "P"])
def test_failed_batch_with_all_outputs_blocks_shipping(screen, tmp_path, monkeypatch, kind, label):
    ctx, args = screen
    run = _clean_run(tmp_path)
    _select_set(ctx, kind, tmp_path)
    driver.step_rv2(ctx, run, "none", [], args)
    assert _ships(run) == "Verdict: ships."
    _fail_after_outputs(monkeypatch, f"{kind}_{label}_render.log")
    driver.step_rv2(ctx, run, "none", [], args)
    assert len(ctx.render_failures) == 1
    assert f"no {kind} count" in _ships(run)
    assert report.read_count(run / f"{kind}_inputs.json") is None


def _select_set(ctx, kind, tmp_path):
    if kind == "rv2joined":
        ctx.rv2_root = _joined_root(tmp_path)


def test_an_earlier_failure_does_not_invalidate_an_independent_attempt(screen, tmp_path):
    ctx, args = screen
    run = _clean_run(tmp_path)
    ctx.render_failures.append("earlier")
    driver.step_rv2(ctx, run, "none", [], args)
    assert _ships(run) == "Verdict: ships."


@pytest.mark.parametrize("step", ["local", "ia", "holdout"])
def test_failed_app_batch_cannot_publish_scores(tmp_path, monkeypatch, step):
    ctx, args, _ = _holdout_world(tmp_path, monkeypatch, ("h1",))
    args.steps = step
    _fail_after_outputs(monkeypatch, "run.log")
    driver.run_steps(ctx, ctx.work, "none", args)
    kind = "heldout" if step == "holdout" else step
    assert ctx.render_failures
    assert not (ctx.work / f"{kind}_confirm_trips.txt").exists()
    assert report.read_count(ctx.work / f"{kind}_inputs.json") is None


@pytest.mark.parametrize("step", ["local", "ia"])
def test_interrupted_rerun_invalidates_prior_evidence(screen, tmp_path, monkeypatch, step):
    ctx, args = screen
    args.steps = step
    run = _clean_run(tmp_path)
    assert _ships(run) == "Verdict: ships."

    def interrupt(*_args):
        raise InterruptedError

    monkeypatch.setattr(driver, "night_names" if step == "local" else "prepare_set", interrupt)
    with pytest.raises(InterruptedError):
        driver.run_steps(ctx, run, "none", args)
    assert "does not ship" in _ships(run)


@pytest.mark.parametrize("step, name", [("local", "001_gold"), ("ia", "019_two")])
def test_source_replacement_changes_the_validation_cache(screen, monkeypatch, step, name):
    ctx, args = screen
    args.steps = step
    source = ctx.night / "src" / f"{name}.mkv"
    caches = []
    original = driver.run

    def run(ctx, cmd, *args, **kwargs):
        if "--cache-dir" in cmd and cmd[2] == source:
            caches.append(cmd[cmd.index("--cache-dir") + 1])
        return original(ctx, cmd, *args, **kwargs)

    monkeypatch.setattr(driver, "run", run)
    driver.run_steps(ctx, ctx.work, "none", args)
    before = file_key(source)
    stat = source.stat()
    source.write_bytes(b"edited")
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert file_key(source) == before
    driver.run_steps(ctx, ctx.work, "none", args)
    assert len(caches) == 2
    assert caches[0] != caches[1]


def _omit_mapping(ctx):
    names = driver.night_names(ctx)
    names.pop("018_one")
    (ctx.night / "inputs.json").write_text(json.dumps(names), encoding="utf-8")


def test_restricted_ia_scores_available_clip_and_keeps_full_manifest(screen):
    ctx, args = screen
    args.only = ("two",)
    driver.step_ia(ctx, ctx.work, "none", [], args)
    path = ctx.work / "ia_summary.json"
    before = report.read_count(path)["coverage"]
    _omit_mapping(ctx)
    driver.step_ia(ctx, ctx.work, "none", [], args)
    count = report.read_count(path)
    assert count["scored"] == 1
    assert count["coverage"]["manifest"] == ["one.mkv", "two.mkv"]
    assert count["coverage"]["key"]["inputs"] != before["key"]["inputs"]
    assert not report.run_counts(ctx.work, False)["ia"]["full_set"]


def test_selected_ia_clip_requires_a_mapping(screen):
    ctx, args = screen
    _omit_mapping(ctx)
    args.only = ("one",)
    with pytest.raises(SystemExit, match="one.mkv"):
        driver.step_ia(ctx, ctx.work, "none", [], args)


def test_a_name_the_corpus_lists_twice_still_completes_the_set():
    names = ["one.mkv", "two.mkv", "two.mkv"]
    assert inputs.same_members(names, ["two.mkv", "one.mkv", "two.mkv"])
    assert not inputs.same_members(names, ["one.mkv", "two.mkv"])
    assert not inputs.same_members(["one.mkv", "two.mkv"], names)
    assert not inputs.same_members([], [])
