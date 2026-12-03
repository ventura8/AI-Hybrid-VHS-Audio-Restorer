"""The two-pass preset confirmation driver end to end on a fake machine: every render, scoring and git call mocked."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import confirm_presets_plumbing as plumbing
from scripts import confirm_two_pass_presets as driver
from scripts import score_reference
from tests.unit.confirm_presets_fakes import FakeMachine, build_world, fake_run


@pytest.fixture(name="world")
def _world(tmp_path):
    return build_world(tmp_path)


def _ctx(world, argv=()):
    args = driver.parse_args(
        [*argv, "--incumbent-repo", str(world["incumbent"]), "--night-root", str(world["night"]), "--work-root", str(world["work"])]
    )
    world["work"].mkdir(exist_ok=True)
    ctx = driver.Context(args)
    ctx.candidate = world["incumbent"]
    return ctx, args


def _machine(monkeypatch, world, differ=False):
    machine = FakeMachine(world, differ)
    fake_run(monkeypatch, machine)
    monkeypatch.setattr(score_reference, "score_pair", lambda target, wav: {"lsd_db": 1.0, "residual_noise_db": -30.0})
    return machine


def _full_run(world, monkeypatch):
    """main() with every step on the fake machine; returns (out folder, confirm.log text, the machine's calls)."""
    machine = _machine(monkeypatch, world)
    monkeypatch.setattr(driver, "busy", lambda: [])
    monkeypatch.setattr(driver, "REPO", world["incumbent"])
    driver.main(
        ["apl_v10", "--incumbent-repo", str(world["incumbent"]), "--night-root", str(world["night"]), "--work-root", str(world["work"])]
    )
    return world["work"] / "apl_v10", (world["work"] / "confirm.log").read_text(encoding="utf-8"), machine.calls


def test_every_step_writes_its_verdict(world, monkeypatch):
    out, _log, calls = _full_run(world, monkeypatch)
    summary = json.loads((out / "local_verdict.json").read_text(encoding="utf-8"))["summary"]
    assert {key: summary[key] for key in ("scored", "of", "tripped", "hiss_worse")} == {"scored": 2, "of": 2, "tripped": 0, "hiss_worse": 0}
    assert next(out.glob("cand_*/config.yaml")).read_text(encoding="utf-8") == 'two_pass_candidates: ["apl_v10"]\n'
    assert "tune_restoration.py" in json.dumps(calls)


def test_every_step_proves_its_skip_and_logs(world, monkeypatch):
    out, log, _calls = _full_run(world, monkeypatch)
    proofs = [json.loads((out / f"{kind}_skip_proof.json").read_text(encoding="utf-8"))["identical"] for kind in ("ia", "rv2")]
    assert proofs == [True, True]
    expected = (
        "ia: 1 of 2 inputs read 2+ scenes",
        "rv2: 1 multi-scene fixtures scored (1 one-scene identical)",
        "night/new matches fresh 04cef16 renders",
    )
    assert [line for line in expected if line not in log] == []


def test_a_second_run_reuses_reports_and_renders(world, monkeypatch):
    _machine(monkeypatch, world)
    ctx, args = _ctx(world, ["--steps", "local"])
    out = world["work"] / "none"
    out.mkdir()
    driver.step_local(ctx, out, [], args)
    machine = _machine(monkeypatch, world)
    driver.step_local(ctx, out, [], args)
    assert not any("validate_restoration.py" in " ".join(call) for call in machine.calls)


def test_a_missing_render_is_logged_not_scored(world, monkeypatch):
    _machine(monkeypatch, world)
    ctx, args = _ctx(world)
    monkeypatch.setattr(driver, "render_folder", lambda *a: None)
    monkeypatch.setattr(driver, "ensure_incumbents", lambda *a: None)
    monkeypatch.setattr(driver, "stored_is_current", lambda ctx, label: True)
    out = world["work"] / "none"
    out.mkdir()
    driver.step_local(ctx, out, [], args)
    assert "score: 001_tata missing (S False, P False)" in (world["work"] / "confirm.log").read_text(encoding="utf-8")


def test_an_incumbent_checkout_off_its_revision_is_refused(world, monkeypatch):
    _machine(monkeypatch, world, differ=True)
    ctx, _args = _ctx(world)
    with pytest.raises(SystemExit, match="is not 04cef16"):
        driver.check_incumbent(ctx)
    ctx.checked = True
    driver.check_incumbent(ctx)


def test_a_stale_night_new_is_not_reused(world, monkeypatch):
    _machine(monkeypatch, world)
    (world["night"] / "new" / "018_one_Auto_Cleaned.mkv").write_bytes(b"older")
    ctx, _args = _ctx(world)
    assert driver.incumbent_output(ctx, "019_two") is None
    record = json.loads((world["work"] / "provenance_new.json").read_text(encoding="utf-8"))
    assert record["clips"] == ["018_one", "019_two"] and record["same"] is False


def test_provenance_is_redone_when_the_revision_changes(world, monkeypatch):
    machine = _machine(monkeypatch, world)
    ctx, _args = _ctx(world)
    assert driver.stored_is_current(ctx, "fix")
    renders = len(machine.calls)
    assert driver.stored_is_current(ctx, "fix")
    assert len(machine.calls) == renders
    ctx.rev = "other"
    ctx.checked = True
    driver.stored_is_current(ctx, "fix")
    assert len(machine.calls) > renders


def test_an_unsound_skip_stops_the_run(world):
    ctx, _args = _ctx(world)
    side = {"S": lambda row: None, "P": lambda row: None}
    with pytest.raises(SystemExit, match="no clip is marked identical"):
        driver.prove_skip(ctx, "ia", side, {"excerpt": "one.mkv"}, world["work"], {"rev": "r"})
    assert "NOT identical" in (world["work"] / "confirm.log").read_text(encoding="utf-8")


def test_a_skip_proof_holds_only_under_its_key(tmp_path):
    path = tmp_path / "proof.json"
    assert not driver.proof_current(path, {"rev": "a"})
    path.write_text(json.dumps({"key": {"rev": "a"}, "identical": True}), encoding="utf-8")
    assert driver.proof_current(path, {"rev": "a"})
    assert not driver.proof_current(path, {"rev": "b"})


def test_tune_render_with_no_rows_renders_nothing(world, monkeypatch):
    machine = _machine(monkeypatch, world)
    ctx, _args = _ctx(world)
    folder = driver.tune_render(ctx, ("rv2", "P", ctx.incumbent, "rv2_empty", ["x"]), [], world["work"])
    assert folder.name == "excerpts" and not machine.calls


def test_run_logs_the_command_and_its_eta(world, monkeypatch):
    ctx, _args = _ctx(world)
    seen = {}
    fake_run(monkeypatch, lambda cmd, **kw: seen.update(cmd=cmd, cwd=kw["cwd"]) or SimpleNamespace(returncode=3))
    assert driver.run(ctx, ["tool", Path("x")], world["work"], world["work"] / "o.log", progress=("t", lambda: 0, 4)) == 3
    assert seen["cmd"] == ["tool", "x"] and "$ tool x" in (world["work"] / "o.log").read_text(encoding="utf-8")


def test_a_failed_render_is_recorded(world, monkeypatch):
    ctx, _args = _ctx(world)
    fake_run(monkeypatch, lambda cmd, **kw: SimpleNamespace(returncode=1))
    (world["night"] / "src").mkdir(parents=True, exist_ok=True)
    (world["night"] / "src" / "clip.mkv").write_bytes(b"x")
    driver.render_folder(ctx, world["work"] / "cand_x", world["incumbent"], "a: 1", ["clip"])
    assert ctx.render_failures == ["cand_x"]


def test_main_exits_non_zero_after_a_failed_render(world, monkeypatch):
    monkeypatch.setattr(driver, "busy", lambda: [])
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
    answers = iter([["python restore_audio_hybrid.py x"], []])
    monkeypatch.setattr(driver, "busy", lambda: next(answers))
    monkeypatch.setattr(driver.time, "sleep", lambda seconds: None)
    driver.wait_idle(ctx, False)
    assert "waiting" in (world["work"] / "confirm.log").read_text(encoding="utf-8")
    driver.wait_idle(ctx, True)


def test_busy_reads_the_process_list(world, monkeypatch):
    ctx, _args = _ctx(world)
    out = "python restore_audio_hybrid.py a\npython -m scripts.confirm_two_pass_presets\n"
    fake_run(monkeypatch, lambda cmd, **kw: SimpleNamespace(stdout=out))
    monkeypatch.setattr(driver, "tool", lambda name: name)
    assert driver.busy() == ["python restore_audio_hybrid.py a"]


def test_count_scenes_extracts_once_and_segments(tmp_path, monkeypatch):
    from modules import two_pass

    calls = []
    fake_run(monkeypatch, lambda cmd, **kw: calls.append(cmd) or Path(cmd[-1]).write_bytes(b"w"))
    monkeypatch.setattr(two_pass, "_segmentation", lambda wav, folder: SimpleNamespace(scenes=[1, 2, 3]))
    assert driver.count_scenes(tmp_path / "clip.mp4", tmp_path / "cache") == 3
    assert driver.count_scenes(tmp_path / "clip.mp4", tmp_path / "cache") == 3
    assert len(calls) == 1


def test_tool_resolves_or_exits(monkeypatch):
    monkeypatch.setattr(plumbing.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="ffmpeg is not installed"):
        plumbing.tool("ffmpeg")
    monkeypatch.setattr(plumbing.shutil, "which", lambda name: f"/bin/{name}")
    assert plumbing.tool("git") == "/bin/git"


def _joined_root(tmp_path):
    root = tmp_path / "joined"
    (root / "tune" / "excerpts").mkdir(parents=True)
    (root / "en").mkdir()
    rows = [{"excerpt": name, "source_wav": name.replace(".mkv", ".src.wav")} for name in ("join00hiss.mkv", "one.mkv")]
    (root / "tune" / "manifest.json").write_text(json.dumps({"tapes_dir": "x", "excerpts": rows}), encoding="utf-8")
    for row in rows:
        (root / "tune" / "excerpts" / row["excerpt"]).write_bytes(b"clip")
    (root / "en" / "join00_hiss_target.wav").write_bytes(b"t")
    return root


def test_rv2_root_runs_the_step_on_the_joined_set(world, monkeypatch, tmp_path):
    _machine(monkeypatch, world)
    ctx, args = _ctx(world, ["--rv2-root", str(_joined_root(tmp_path))])
    out = world["work"] / "none"
    out.mkdir()
    driver.step_rv2(ctx, out, "none", [], args)
    scores = json.loads((out / "rv2joined_reference.json").read_text(encoding="utf-8"))
    assert list(scores) == ["join00_hiss"] and set(scores["join00_hiss"]) == {"S", "P"}
    assert (out / "rv2joined_summary.json").exists() and (out / "rv2joined_skip_proof.json").exists()
    assert (world["work"] / "scenes_rv2joined.json").exists()


def test_rv2_paths_follow_the_root(world, tmp_path):
    ctx, _args = _ctx(world)
    assert (driver.rv2_kind(ctx), driver.rv2_targets(ctx)) == ("rv2", world["incumbent"] / "artifacts" / "realistic-v2" / "en")
    ctx.rv2_root = tmp_path
    expected = ("rv2joined", tmp_path / "en", tmp_path / "tune")
    assert (driver.rv2_kind(ctx), driver.rv2_targets(ctx), driver.source_dir(ctx, "rv2joined")) == expected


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
