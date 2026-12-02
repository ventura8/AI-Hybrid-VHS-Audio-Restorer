"""The two-pass preset confirmation driver end to end on a fake machine: every render, scoring and git call mocked."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import confirm_two_pass_presets as driver
from scripts import score_reference

NIGHT = {
    "000_tape": "E:/tapes/tape.mp4",
    "001_tata": "E:/tapes/tata.mp4",
    "018_one": "E:/ia/one.mp4",
    "019_two": "E:/ia/two.mp4",
}
AGGREGATE = {"dsp.hiss_pump_db": {"output": {"median": 1.0}}}


class FakeMachine:
    """Answers the driver's subprocess calls: git, ffmpeg, the app, tune_restoration, the scorers and pass 1."""

    def __init__(self, world, differ=False):
        self.world, self.differ, self.calls = world, differ, []

    def __call__(self, cmd, **kwargs):
        cmd = [str(part) for part in cmd]
        self.calls.append(cmd)
        for key, handler in self.HANDLERS:
            if any(key in part for part in cmd):
                return handler(self, cmd, kwargs)
        return SimpleNamespace(returncode=0, stdout="")

    def git(self, cmd, _kwargs):
        if "ls-tree" in cmd:
            return SimpleNamespace(returncode=0, stdout="100644 blob abc\tmodules/a.py\n")
        return SimpleNamespace(returncode=0, stdout="zzz\n" if self.differ else "abc\n")

    def ffmpeg(self, cmd, _kwargs):
        source = Path(cmd[cmd.index("-i") + 1])
        if cmd[-1] == "-":
            return SimpleNamespace(returncode=0, stdout=source.read_bytes())
        Path(cmd[-1]).write_bytes(b"wav")
        return SimpleNamespace(returncode=0, stdout=b"")

    def app(self, cmd, kwargs):
        for name in cmd[2:]:
            (Path(kwargs["cwd"]) / f"{Path(name).stem}_Auto_Cleaned.mkv").write_bytes(b"audio")
        return SimpleNamespace(returncode=0)

    def tune(self, cmd, _kwargs):
        name, grid = cmd[cmd.index("--name") + 1], Path(cmd[cmd.index("--grid") + 1])
        target = self.world["incumbent"] / "experiments" / f"tune_{name}"
        folder = target / "runs" / f"auto__{grid.stem[len('grid_'):]}" / "excerpts"
        folder.mkdir(parents=True, exist_ok=True)
        for row in json.loads((target / "manifest.json").read_text(encoding="utf-8"))["excerpts"]:
            stem, suffix = Path(row["excerpt"]).stem, Path(row["excerpt"]).suffix
            (folder / f"{stem}_Auto_Cleaned{suffix}").write_bytes(b"audio")
        return SimpleNamespace(returncode=0)

    def validate(self, cmd, _kwargs):
        report = Path(cmd[cmd.index("--report") + 1])
        variants = {label: {"aggregate": AGGREGATE} for label in ("S", "P")}
        report.write_text(json.dumps({"variants": variants}), encoding="utf-8")
        return SimpleNamespace(returncode=0)

    def scenes(self, cmd, _kwargs):
        record, listing = Path(cmd[-3]), Path(cmd[-1])
        stems = [Path(line).stem for line in listing.read_text(encoding="utf-8").splitlines()]
        record.write_text(json.dumps({stem: 1 if stem.startswith("one") else 2 for stem in stems}), encoding="utf-8")
        return SimpleNamespace(returncode=0)

    HANDLERS = (
        ("scenes", scenes),
        ("git", git),
        ("ffmpeg", ffmpeg),
        ("restore_audio_hybrid.py", app),
        ("tune_restoration.py", tune),
        ("validate_restoration.py", validate),
    )


@pytest.fixture(name="world")
def _world(tmp_path):
    incumbent, night, work = tmp_path / "main", tmp_path / "night", tmp_path / "work"
    (night / "src").mkdir(parents=True)
    (night / "fix").mkdir()
    (night / "new").mkdir()
    (night / "inputs.json").write_text(json.dumps(NIGHT), encoding="utf-8")
    for name in NIGHT:
        (night / "src" / f"{name}.mkv").write_bytes(b"source")
    (night / "fix" / "000_tape_Auto_Cleaned.mkv").write_bytes(b"audio")
    (night / "new" / "018_one_Auto_Cleaned.mkv").write_bytes(b"audio")
    (night / "new" / "019_two_Auto_Cleaned.mkv").write_bytes(b"audio")
    incumbent.mkdir()
    (incumbent / "config.yaml").write_text("two_pass_candidates: []\n", encoding="utf-8")
    (incumbent / "scripts" / "tune_grids").mkdir(parents=True)
    (incumbent / driver.GRID_REL).write_text((driver.REPO / driver.GRID_REL).read_text(encoding="utf-8"), encoding="utf-8")
    for kind, rows in (("ia", ["one.mkv", "two.mkv"]), ("rv2", ["one.mkv", "mid00azimuthm15.mkv"])):
        source = incumbent / "experiments" / f"tune_{driver.SOURCES[kind]}"
        (source / "excerpts").mkdir(parents=True)
        excerpts = [{"excerpt": row, "source_wav": row.replace(".mkv", ".src.wav")} for row in rows]
        (source / "manifest.json").write_text(json.dumps({"tapes_dir": "x", "excerpts": excerpts}), encoding="utf-8")
        for row in excerpts:
            (source / "excerpts" / row["excerpt"]).write_bytes(b"clip")
    (incumbent / "artifacts" / "realistic-v2" / "en").mkdir(parents=True)
    (incumbent / "artifacts" / "realistic-v2" / "en" / "mid00_azimuth_m15_target.wav").write_bytes(b"t")
    return {"incumbent": incumbent, "night": night, "work": work}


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
    monkeypatch.setattr(driver.subprocess, "run", machine)
    monkeypatch.setattr(score_reference, "score_pair", lambda target, wav: {"lsd_db": 1.0, "residual_noise_db": -30.0})
    return machine


def test_every_step_runs_on_the_fake_machine(world, monkeypatch):
    machine = _machine(monkeypatch, world)
    monkeypatch.setattr(driver, "busy", lambda ctx: [])
    argv = ["apl_v10", "--incumbent-repo", str(world["incumbent"]), "--night-root", str(world["night"]), "--work-root", str(world["work"])]
    monkeypatch.setattr(driver, "REPO", world["incumbent"])
    driver.main(argv)
    out = world["work"] / "apl_v10"
    log = (world["work"] / "confirm.log").read_text(encoding="utf-8")
    assert json.loads((out / "local_verdict.json").read_text(encoding="utf-8"))["summary"] == {
        "scored": 2,
        "of": 2,
        "tripped": 0,
        "hiss_worse": 0,
    }
    assert json.loads((out / "ia_skip_proof.json").read_text(encoding="utf-8"))["identical"]
    assert json.loads((out / "rv2_skip_proof.json").read_text(encoding="utf-8"))["identical"]
    assert "ia: 1 of 2 inputs read 2+ scenes" in log and "rv2: 1 multi-scene fixtures scored (1 one-scene identical)" in log
    assert "night/new matches" in log and "incumbent checkout matches 04cef16" in log
    assert (out / "cand" / "config.yaml").read_text(encoding="utf-8") == 'two_pass_candidates: ["apl_v10"]\n'
    assert any("tune_restoration.py" in " ".join(call) for call in machine.calls)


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
    (world["work"] / "new_check.json").write_text(json.dumps({"same": True}), encoding="utf-8")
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
    assert not driver.new_is_current(ctx)
    assert not driver.new_is_current(ctx)
    assert driver.incumbent_output(ctx, "019_two") is None


def test_an_unsound_skip_is_reported(world, monkeypatch):
    ctx, _args = _ctx(world)
    side = {"S": lambda row: None, "P": lambda row: None}
    assert not driver.prove_skip(ctx, "ia", side, {"excerpt": "one.mkv"}, world["work"])
    assert "NOT identical" in (world["work"] / "confirm.log").read_text(encoding="utf-8")


def test_tune_render_with_no_rows_renders_nothing(world, monkeypatch):
    machine = _machine(monkeypatch, world)
    ctx, _args = _ctx(world)
    folder = driver.tune_render(ctx, ("rv2", "P", ctx.incumbent, "rv2_empty", ["x"]), [], world["work"])
    assert folder.name == "excerpts" and not machine.calls


def test_run_logs_the_command_and_its_eta(world, monkeypatch):
    ctx, _args = _ctx(world)
    seen = {}
    monkeypatch.setattr(driver.subprocess, "run", lambda cmd, **kw: seen.update(cmd=cmd, cwd=kw["cwd"]) or SimpleNamespace(returncode=3))
    assert driver.run(ctx, ["tool", Path("x")], world["work"], world["work"] / "o.log", progress=("t", lambda: 0, 4)) == 3
    assert seen["cmd"] == ["tool", "x"] and "$ tool x" in (world["work"] / "o.log").read_text(encoding="utf-8")


def test_eta_logs_each_new_count(world, monkeypatch):
    ctx, _args = _ctx(world)
    counts = iter([0, 3, 3, 6])
    waits = iter([False, False, False, True])
    stop = SimpleNamespace(wait=lambda seconds: next(waits))
    monkeypatch.setattr(driver.time, "time", lambda: 100.0)
    driver._eta(ctx, "ia P", lambda: next(counts), 9, stop)
    log = (world["work"] / "confirm.log").read_text(encoding="utf-8")
    assert log.count("ia P:") == 2


def test_wait_idle_waits_for_other_jobs(world, monkeypatch):
    ctx, _args = _ctx(world)
    answers = iter([["python restore_audio_hybrid.py x"], []])
    monkeypatch.setattr(driver, "busy", lambda c: next(answers))
    monkeypatch.setattr(driver.time, "sleep", lambda seconds: None)
    driver.wait_idle(ctx, False)
    assert "waiting" in (world["work"] / "confirm.log").read_text(encoding="utf-8")
    driver.wait_idle(ctx, True)


def test_busy_reads_the_process_list(world, monkeypatch):
    ctx, _args = _ctx(world)
    out = "python restore_audio_hybrid.py a\npython -m scripts.confirm_two_pass_presets\n"
    monkeypatch.setattr(driver.subprocess, "run", lambda cmd, **kw: SimpleNamespace(stdout=out))
    assert driver.busy(ctx) == ["python restore_audio_hybrid.py a"]


def test_count_scenes_extracts_once_and_segments(tmp_path, monkeypatch):
    from modules import two_pass

    calls = []
    monkeypatch.setattr(driver.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or Path(cmd[-1]).write_bytes(b"w"))
    monkeypatch.setattr(two_pass, "_segmentation", lambda wav, folder: SimpleNamespace(scenes=[1, 2, 3]))
    assert driver.count_scenes(tmp_path / "clip.mp4", tmp_path / "cache") == 3
    assert driver.count_scenes(tmp_path / "clip.mp4", tmp_path / "cache") == 3
    assert len(calls) == 1
