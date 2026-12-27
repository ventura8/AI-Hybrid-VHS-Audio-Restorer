"""Second half of the tests of ``test_confirm_two_pass_presets_run`` (split to keep each file's maintainability index at or above 20)."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import confirm_presets_plumbing as plumbing
from scripts import confirm_presets_scenes as scenes
from scripts import confirm_two_pass_presets as driver
from tests.unit.confirm_presets_fakes import build_world, fake_run
from tests.unit.test_confirm_two_pass_presets_run import _ctx, _joined_root, _machine


@pytest.fixture(name="world")
def _world(tmp_path):
    return build_world(tmp_path)


def test_run_logs_the_command_and_its_eta(world, monkeypatch):
    ctx, _args = _ctx(world)
    seen = {}
    fake_run(monkeypatch, lambda cmd, **kw: seen.update(cmd=cmd, cwd=kw["cwd"]) or SimpleNamespace(returncode=3))
    assert driver.run(ctx, ["tool", Path("x")], world["work"], world["work"] / "o.log", progress=("t", lambda: 0, 4)) == 3
    assert seen["cmd"] == ["tool", "x"]
    assert "$ tool x" in (world["work"] / "o.log").read_text(encoding="utf-8")


def test_a_failed_render_is_recorded(world, monkeypatch):
    ctx, _args = _ctx(world)
    fake_run(monkeypatch, lambda cmd, **kw: SimpleNamespace(returncode=1))
    (world["night"] / "src").mkdir(parents=True, exist_ok=True)
    (world["night"] / "src" / "clip.mkv").write_bytes(b"x")
    driver.render_folder(ctx, world["work"] / "cand_x", world["incumbent"], "a: 1", ["clip"])
    assert ctx.render_failures == ["cand_x"]


def test_main_exits_non_zero_after_a_failed_render(world, monkeypatch):
    monkeypatch.setattr(driver, "busy", lambda: [])
    monkeypatch.setattr(driver, "IDLE_RECHECK_S", 0)
    monkeypatch.setattr(driver, "run_steps", lambda ctx, out, tag, args: ctx.render_failures.append("cand_x"))
    argv = ["--incumbent-repo", str(world["incumbent"]), "--night-root", str(world["night"]), "--work-root", str(world["work"])]
    world["work"].mkdir(exist_ok=True)
    with pytest.raises(SystemExit) as stop:
        driver.main(argv)
    assert stop.value.code == 1
    assert "render failed in cand_x: exit 1" in (world["work"] / "confirm.log").read_text(encoding="utf-8")


def test_eta_logs_each_new_count(world, monkeypatch):
    ctx, _args = _ctx(world)
    counts = iter([0, 3, 3, 6])
    waits = iter([False, False, False, True])
    stop = SimpleNamespace(wait=lambda seconds: next(waits))
    monkeypatch.setattr(plumbing.time, "time", lambda: 100.0)
    plumbing._eta(ctx, "ia P", lambda: next(counts), 9, stop)
    log = (world["work"] / "confirm.log").read_text(encoding="utf-8")
    assert log.count("ia P:") == 2


def test_wait_idle_waits_for_other_jobs(world, monkeypatch):
    ctx, _args = _ctx(world)
    answers = iter([["python restore_audio_hybrid.py x"], [], [], [], []])
    monkeypatch.setattr(driver, "busy", lambda: next(answers))
    monkeypatch.setattr(driver.time, "sleep", lambda seconds: None)
    driver.wait_idle(ctx, False)
    assert "waiting" in (world["work"] / "confirm.log").read_text(encoding="utf-8")
    driver.wait_idle(ctx, True)


def test_busy_reads_the_process_list(world, monkeypatch):
    ctx, _args = _ctx(world)
    out = "python restore_audio_hybrid.py a\npython -m scripts.confirm_two_pass_presets\n"
    fake_run(monkeypatch, lambda cmd, **kw: SimpleNamespace(stdout=out, returncode=0))
    monkeypatch.setattr(driver, "tool", lambda name: name)
    monkeypatch.setattr(driver.processes, "on_windows", lambda: True)
    assert driver.busy() == ["python restore_audio_hybrid.py a"]


def test_count_scenes_extracts_once_and_segments(tmp_path, monkeypatch):
    from modules import two_pass

    calls = []
    fake_run(monkeypatch, lambda cmd, **kw: calls.append(cmd) or Path(cmd[-1]).write_bytes(b"w"))
    monkeypatch.setattr(two_pass, "_segmentation", lambda wav, folder: SimpleNamespace(scenes=[1, 2, 3]))
    assert scenes.count_scenes(tmp_path / "clip.mp4", tmp_path / "cache") == 3
    assert scenes.count_scenes(tmp_path / "clip.mp4", tmp_path / "cache") == 3
    assert len(calls) == 1


def test_tool_resolves_or_exits(monkeypatch):
    monkeypatch.setattr(plumbing.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="ffmpeg is not installed"):
        plumbing.tool("ffmpeg")
    monkeypatch.setattr(plumbing.shutil, "which", lambda name: f"/bin/{name}")
    assert plumbing.tool("git") == "/bin/git"


def test_rv2_root_runs_the_step_on_the_joined_set(world, monkeypatch, tmp_path):
    _machine(monkeypatch, world)
    ctx, args = _ctx(world, ["--rv2-root", str(_joined_root(tmp_path))])
    out = world["work"] / "none"
    out.mkdir()
    driver.step_rv2(ctx, out, "none", [], args)
    scores = json.loads((out / "rv2joined_reference.json").read_text(encoding="utf-8"))
    assert list(scores) == ["join00_hiss"]
    assert set(scores["join00_hiss"]) == {"S", "P"}
    assert (out / "rv2joined_summary.json").exists()
    assert (out / "rv2joined_skip_proof.json").exists()
    assert list(world["work"].glob("scenes_rv2joined_*.json"))


def test_rv2_paths_follow_the_root(world, tmp_path):
    ctx, _args = _ctx(world)
    assert (driver.rv2_kind(ctx), driver.rv2_targets(ctx)) == ("rv2", world["incumbent"] / "artifacts" / "realistic-v2" / "en")
    ctx.rv2_root = tmp_path
    assert driver.rv2_kind(ctx) == "rv2joined"
    assert driver.rv2_targets(ctx) == tmp_path / "en"
    assert driver.source_dir(ctx, "rv2joined") == tmp_path / "tune"


def test_split_halves_render_and_score_their_own_inputs(world, monkeypatch):
    names = driver.local_names(driver.night_names(_ctx(world)[0]), None)
    scored = []
    for split in ("laptop", "desktop"):
        _machine(monkeypatch, world)
        ctx, args = _ctx(world, ["--steps", "local", "--split", split])
        out = world["work"] / split
        out.mkdir()
        driver.step_local(ctx, out, [], args)
        scored.append(json.loads((out / "local_verdict.json").read_text(encoding="utf-8"))["summary"]["of"])
    assert sum(scored) == len(names)


def test_busy_reads_a_timed_out_query_as_busy(monkeypatch):
    def hang(cmd, **kw):
        assert kw["timeout"] == driver.PROCESS_QUERY_TIMEOUT_S
        raise driver.subprocess.TimeoutExpired(cmd, kw["timeout"])

    fake_run(monkeypatch, hang)
    monkeypatch.setattr(driver, "tool", lambda name: name)
    monkeypatch.setattr(driver.processes, "on_windows", lambda: True)
    assert driver.busy() == [driver.PROCESS_QUERY_TIMED_OUT]


def test_wait_idle_needs_three_idle_readings_in_a_row(world, monkeypatch):
    ctx, _args = _ctx(world)
    answers = iter([[], [], ["python restore_audio_hybrid.py x"], [], [], [], ["never read"]])
    slept = []
    monkeypatch.setattr(driver, "busy", lambda: next(answers))
    monkeypatch.setattr(driver.time, "sleep", slept.append)
    driver.wait_idle(ctx, False)
    assert next(answers) == ["never read"]
    assert slept == [60, 60, 300, 60, 60]


@pytest.mark.parametrize("done", [SimpleNamespace(stdout="python x.py", returncode=1), SimpleNamespace(stdout="  ", returncode=0)])
def test_busy_reads_a_failed_or_empty_query_as_busy(monkeypatch, done):
    fake_run(monkeypatch, lambda cmd, **kw: done)
    monkeypatch.setattr(driver, "tool", lambda name: name)
    monkeypatch.setattr(driver.processes, "on_windows", lambda: True)
    assert driver.busy() == [driver.PROCESS_QUERY_FAILED]
