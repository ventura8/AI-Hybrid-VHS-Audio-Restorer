"""Retry confirmation with fresh contexts and real tuner logic over a fake application."""

import json
import subprocess
from pathlib import Path

import pytest

from scripts import confirm_two_pass_presets as driver
from scripts import report_two_pass_confirmation as report
from scripts import tune_restoration as tuner
from tests.unit.confirm_presets_fakes import build_world
from tests.unit.test_confirm_presets_search_holdout import _holdout_world
from tests.unit.test_confirm_two_pass_presets_run import _ctx, _joined_root, _machine
from tests.unit.test_report_two_pass_confirmation import _clean_run, _ships


def _fresh(ctx, args):
    fresh = driver.Context(args)
    fresh.candidate = ctx.candidate
    fresh.rv2_root = ctx.rv2_root
    return fresh


def _fail_once(monkeypatch, prefix):
    original = driver.run
    batches = []

    def run(ctx, cmd, cwd, out, **kwargs):
        code = original(ctx, cmd, cwd, out, **kwargs)
        if out.name == "run.log" and cwd.name.startswith(prefix):
            batches.append(cmd[2:])
            if len(batches) == 1:
                return 1
        return code

    monkeypatch.setattr(driver, "run", run)
    return batches


@pytest.mark.parametrize("wrote_output", [False, True])
def test_replaced_source_cannot_inherit_failed_extraction(tmp_path, monkeypatch, wrote_output):
    ctx, args, _ = _holdout_world(tmp_path, monkeypatch)
    name = "001_gold"
    folders = []

    def restore(_ctx, _cmd, cwd, _out, **_kwargs):
        folders.append(cwd)
        extracted = cwd / ".temp_work_001_gold" / "original.wav"
        if not extracted.exists():
            extracted.parent.mkdir()
            extracted.write_bytes((cwd / f"{name}.mkv").read_bytes())
        if wrote_output or len(folders) > 1:
            (cwd / f"{name}{driver.SUFFIX}.mkv").write_bytes(extracted.read_bytes())
        return int(len(folders) == 1)

    monkeypatch.setattr(driver, "run", restore)
    driver.ensure_incumbents(ctx, [name])
    assert ctx.render_failures
    (ctx.night / "src" / f"{name}.mkv").write_bytes(b"replacement")
    (folders[0] / f"{name}.mkv").write_bytes(b"replacement")
    fresh = _fresh(ctx, args)
    driver.ensure_incumbents(fresh, [name])
    assert folders[0] != folders[1]
    assert driver.incumbent_output(fresh, name).read_bytes() == b"replacement"
    driver.ensure_incumbents(_fresh(ctx, args), [name])
    assert len(folders) == 2


@pytest.mark.parametrize(
    "step,prefix",
    [("local", "cand_"), ("local", "incumbent_"), ("ia", "cand_"), ("ia", "incumbent_"), ("holdout", "heldout_cand_")],
)
def test_fresh_context_retries_failed_outputs_before_publishing(tmp_path, monkeypatch, step, prefix):
    ctx, args, _ = _holdout_world(tmp_path, monkeypatch, ("h1",))
    args.steps = step
    batches = _fail_once(monkeypatch, prefix)
    kind = {"holdout": "heldout"}.get(step, step)
    record = ctx.work / f"{kind}_inputs.json"
    driver.run_steps(ctx, ctx.work, "none", args)
    assert report.read_count(record) is None
    driver.run_steps(_fresh(ctx, args), ctx.work, "none", args)
    assert batches == [batches[0]] * 2
    assert report.read_count(record) is not None
    driver.run_steps(_fresh(ctx, args), ctx.work, "none", args)
    assert len(batches) == 2


def test_interrupted_output_cannot_pass_on_a_retry_that_writes_nothing(tmp_path, monkeypatch):
    ctx, args, _ = _holdout_world(tmp_path, monkeypatch)
    folder = ctx.work / "batch"
    output = folder / "001_gold_Auto_Cleaned.mkv"

    def interrupt(*_args, **_kwargs):
        output.write_bytes(b"unfinished")
        raise InterruptedError

    monkeypatch.setattr(driver, "run", interrupt)
    with pytest.raises(InterruptedError):
        driver.render_folder(ctx, folder, ctx.candidate, "cfg", ["001_gold"])
    assert driver.first_output(folder, "001_gold") is None
    monkeypatch.setattr(driver, "run", lambda *_args, **_kwargs: 0)
    retry = _fresh(ctx, args)
    driver.render_folder(retry, folder, retry.candidate, "cfg", ["001_gold"])
    assert retry.render_failures == ["batch"]
    assert not output.exists()


def test_partial_retry_does_not_clear_another_tapes_failure(tmp_path, monkeypatch):
    ctx, args, _ = _holdout_world(tmp_path, monkeypatch)
    batches = _fail_once(monkeypatch, "cand_")
    driver.step_local(ctx, ctx.work, [], args)
    for name in ("001_gold", "000_tape"):
        args.only = (name,)
        driver.step_local(_fresh(ctx, args), ctx.work, [], args)
    assert batches[1:] == [["001_gold.mkv"], ["000_tape.mkv"]]


def test_failed_local_batch_cannot_seed_a_different_screen(tmp_path, monkeypatch):
    ctx, args, _ = _holdout_world(tmp_path, monkeypatch)
    skip = driver.local_skip.LocalSkip(ctx.work, {}, "config", "auto")
    skip.add("001_gold", ctx.night / "src/001_gold.mkv")
    monkeypatch.setattr(driver.local_skip, "for_run", lambda *_args: skip)
    batches = _fail_once(monkeypatch, "cand_")
    for name in ("cand_a", "cand_b", "cand_c"):
        driver.local_skip.render_local(_fresh(ctx, args), ctx.work / name, [], ["001_gold"], driver)
    assert batches == [["001_gold.mkv"]] * 2
    assert (ctx.work / "cand_c/001_gold_Auto_Cleaned.mkv").is_file()


class _TunerRun:
    """Run the actual tuner CLI in process. Only the app, probe and media checks are fakes."""

    def __init__(self, monkeypatch):
        self.original = driver.run
        self.fail_repo = None
        self.calls = []
        self.codes = []
        self.tuners = []
        self.outer_failure = None
        self.monkeypatch = monkeypatch

    def subprocess_run(self, cmd, **kwargs):
        if cmd[1] == "-c":
            resolved = tuner.load_grid(Path(kwargs["cwd"]) / "config.yaml")
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(resolved))
        repo = Path(cmd[1]).parent
        assert kwargs["env"]["PYTHONPATH"] == str(repo)
        return self.app(repo, cmd, kwargs.get("check"))

    def app(self, repo, cmd, check):
        self.calls.append((repo, cmd[2:]))
        for path in cmd[2:]:
            tuner.output_path(Path(path), driver.SUFFIX).write_bytes(b"audio")
        status = 13 if repo == self.fail_repo else 0
        if status and check:
            raise subprocess.CalledProcessError(status, cmd)
        return subprocess.CompletedProcess(cmd, status)

    def __call__(self, ctx, cmd, cwd, out, **kwargs):
        if not out.name.endswith("_render.log"):
            return self.original(ctx, cmd, cwd, out, **kwargs)
        self.tuners.append(Path(cmd[1]))
        with self.monkeypatch.context() as patch:
            patch.chdir(cwd)
            patch.setattr(tuner, "REPO", Path(cmd[1]).parent.parent)
            patch.setattr(tuner, "is_valid_video", lambda path: path.is_file())
            patch.setattr(tuner.subprocess, "run", self.subprocess_run)
            code = tuner.main(list(map(str, cmd[2:])))
        if self.outer_failure == cwd:
            code = 13
        self.codes.append((cwd, code))
        return code


def _separate_checkouts(ctx, tmp_path):
    ctx.candidate = tmp_path / "candidate"
    (ctx.candidate / driver.GRID_REL).parent.mkdir(parents=True)
    for name in (driver.CONFIG_NAME, driver.GRID_REL):
        (ctx.candidate / name).write_bytes((ctx.incumbent / name).read_bytes())


def _fixture_run(tmp_path, monkeypatch, kind):
    world = build_world(tmp_path)
    _machine(monkeypatch, world)
    ctx, args = _ctx(world)
    _separate_checkouts(ctx, tmp_path)
    monkeypatch.setattr(
        driver.receipts,
        "checkout_identity",
        lambda repo: {"path": str(Path(repo).resolve()), "config": (Path(repo) / "config.yaml").read_text(encoding="utf-8")},
    )
    if kind == "rv2joined":
        ctx.rv2_root = _joined_root(tmp_path)
    return ctx, args


@pytest.mark.parametrize("kind", ["rv2", "rv2joined"])
@pytest.mark.parametrize("side", ["incumbent", "candidate"])
@pytest.mark.parametrize("boundary", ["app", "outer"])
def test_real_tuner_propagates_app_failure_and_retries_before_shipping(tmp_path, monkeypatch, kind, side, boundary):
    ctx, args = _fixture_run(tmp_path, monkeypatch, kind)
    failed = getattr(ctx, side)
    run = _TunerRun(monkeypatch)
    setattr(run, {"app": "fail_repo", "outer": "outer_failure"}[boundary], failed)
    monkeypatch.setattr(driver, "run", run)
    out = _clean_run(tmp_path)
    driver.step_rv2(ctx, out, "none", [], args)
    _check_failed(ctx, run, failed, out, kind)
    run.fail_repo = run.outer_failure = None
    first = dict(run.calls)[failed]
    driver.step_rv2(_fresh(ctx, args), out, "none", [], args)
    assert run.calls[2:] == [(failed, first)]
    assert set(run.tuners) == {ctx.candidate / "scripts/tune_restoration.py"}
    assert _ships(out) == "Verdict: ships."


def _check_failed(ctx, run, failed, out, kind):
    assert (failed, 13) in run.codes
    assert [repo for repo, _ in run.calls] == [ctx.incumbent, ctx.candidate]
    assert f"no {kind} count" in _ships(out)
    assert not (out / f"{kind}_skip_proof.json").exists()
