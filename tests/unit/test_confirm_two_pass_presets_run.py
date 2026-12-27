"""The two-pass preset confirmation driver end to end on a fake machine: every render, scoring and git call mocked."""

import json

import pytest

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
    monkeypatch.setattr(
        score_reference,
        "score_pair",
        lambda target, wav: {"lsd_db": 1.0, "residual_noise_db": -30.0, "alignment": {"status": "ok"}},
    )
    return machine


def _full_run(world, monkeypatch):
    """main() with every step on the fake machine; returns (out folder, confirm.log text, the machine's calls)."""
    machine = _machine(monkeypatch, world)
    monkeypatch.setattr(driver, "busy", lambda: [])
    monkeypatch.setattr(driver, "IDLE_RECHECK_S", 0)
    monkeypatch.setattr(driver, "REPO", world["incumbent"])
    driver.main(
        ["apl_v10", "--incumbent-repo", str(world["incumbent"]), "--night-root", str(world["night"]), "--work-root", str(world["work"])]
    )
    return world["work"] / "apl_v10", (world["work"] / "confirm.log").read_text(encoding="utf-8"), machine.calls


def test_every_step_writes_its_verdict(world, monkeypatch):
    out, _log, calls = _full_run(world, monkeypatch)
    summary = json.loads((out / "local_verdict.json").read_text(encoding="utf-8"))["summary"]
    assert {key: summary[key] for key in ("scored", "of", "tripped", "hiss_worse")} == {"scored": 2, "of": 2, "tripped": 0, "hiss_worse": 0}
    config = next(out.glob("cand_*/config.yaml")).read_text(encoding="utf-8")
    assert config == 'process_mode: auto\ntwo_pass_candidates: ["apl_v10"]\ntwo_pass_one_scene_regions: false\n'
    assert "tune_restoration.py" in json.dumps(calls)


def test_every_step_proves_its_skip_and_logs(world, monkeypatch):
    out, log, _calls = _full_run(world, monkeypatch)
    proofs = [json.loads((out / f"{kind}_skip_proof.json").read_text(encoding="utf-8"))["identical"] for kind in ("ia", "rv2")]
    assert proofs == [True, True]
    expected = (
        "ia: 1 of 2 inputs read 2+ scenes",
        "rv2: 1 multi-scene fixtures scored (1 one-scene identical)",
        "incumbent checkout matches 04cef16",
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
    out = world["work"] / "none"
    out.mkdir()
    driver.step_local(ctx, out, [], args)
    assert "score: 001_gold missing (S False, P False)" in (world["work"] / "confirm.log").read_text(encoding="utf-8")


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
    assert driver.incumbent_output(ctx, "018_one") is None


def test_provenance_is_redone_when_the_revision_changes(world, monkeypatch):
    machine = _machine(monkeypatch, world)
    ctx, _args = _ctx(world)
    driver.ensure_incumbents(ctx, ["000_tape"])
    machine.calls.clear()
    driver.ensure_incumbents(ctx, ["000_tape"])
    assert not _app_calls(machine)
    ctx.rev = "other"
    driver.ensure_incumbents(ctx, ["000_tape"])
    assert _app_calls(machine) == [["000_tape.mkv"]]


def _app_calls(machine):
    return [cmd[2:] for cmd in machine.calls if cmd[1].endswith("restore_audio_hybrid.py")]


def test_three_matching_samples_do_not_prove_a_fourth_tape(world, monkeypatch):
    _machine(monkeypatch, world)
    ctx, _ = _ctx(world)
    for name in driver.night_names(ctx):
        audio = b"stale" if name == "019_two" else b"audio"
        (ctx.night / "new" / f"{name}_Auto_Cleaned.mkv").write_bytes(audio)
    driver.ensure_incumbents(ctx, ["019_two"])
    assert driver.incumbent_output(ctx, "019_two").read_bytes() == b"audio"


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
    assert folder.name == "excerpts"
    assert not machine.calls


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


@pytest.mark.parametrize("change", ["source", "code"])
def test_candidate_and_scores_refresh_after_a_change(world, monkeypatch, change):
    machine = _machine(monkeypatch, world)
    ctx, args = _ctx(world)
    driver.step_local(ctx, ctx.work, [], args)
    machine.calls.clear()
    if change == "source":
        (ctx.night / "src" / "001_gold.mkv").write_bytes(b"edited")
    else:
        monkeypatch.setattr(driver.local_skip, "code_state", lambda repo: {"head": "abc", "diff_sha256": "edited"})
    driver.step_local(ctx, ctx.work, [], args)
    baseline = [["001_gold.mkv"]] if change == "source" else []
    assert _app_calls(machine) == baseline + [["000_tape.mkv", "001_gold.mkv"]]
    assert any("--report" in cmd for cmd in machine.calls)


@pytest.mark.parametrize("step", ["local", "ia"])
def test_only_tabulates_selected_reports(world, monkeypatch, step):
    machine = _machine(monkeypatch, world)
    ctx, args = _ctx(world, ["--steps", step, "--all-inputs"])
    driver.run_steps(ctx, ctx.work, "none", args)
    name = "000_tape" if step == "local" else "two"
    args.only = (name,)
    machine.calls.clear()
    driver.run_steps(ctx, ctx.work, "none", args)
    assert _tabulated(machine) == [name]
    assert not _app_calls(machine)
    assert not any("--report" in cmd for cmd in machine.calls)


def _tabulated(machine):
    folder = [cmd[cmd.index("--candidate") + 1][2:] for cmd in machine.calls if "--candidate" in cmd][-1]
    return [path.stem for path in driver.Path(folder).glob("*.json")]


def test_untracked_candidate_module_invalidates_resume(world, monkeypatch):
    ctx, args = _ctx(world)
    machine = _machine(monkeypatch, world)
    module = ctx.candidate / "modules" / "new.py"
    module.parent.mkdir()
    module.write_text("x = 1", encoding="utf-8")
    monkeypatch.setattr(driver.local_skip, "_git", lambda repo, *args: "modules/new.py" if "ls-files" in args else "same")
    driver.step_local(ctx, ctx.work, [], args)
    machine.calls.clear()
    module.write_text("x = 2", encoding="utf-8")
    driver.step_local(ctx, ctx.work, [], args)
    assert _app_calls(machine) == [["000_tape.mkv", "001_gold.mkv"]]
    assert any("--report" in cmd for cmd in machine.calls)


def test_reference_abstention_leaves_step_incomplete(world, monkeypatch):
    ctx, args = _ctx(world)
    _machine(monkeypatch, world)
    unaligned = {"alignment": {"status": "abstained"}, "lsd_db": 0.1, "residual_noise_db": -1}
    monkeypatch.setattr(driver, "_rv2_scores", lambda *_args: {"one": {"S": unaligned, "P": unaligned}})
    driver.step_rv2(ctx, ctx.work, "none", [], args)
    assert not (ctx.work / "rv2_summary.json").exists()
    with pytest.raises(SystemExit):
        driver.stop_on_render_failures(ctx)
