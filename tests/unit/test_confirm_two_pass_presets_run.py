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
    monkeypatch.setattr(score_reference, "score_pair", lambda target, wav: {"lsd_db": 1.0, "residual_noise_db": -30.0})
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
    assert next(out.glob("cand_*/config.yaml")).read_text(encoding="utf-8") == 'process_mode: auto\ntwo_pass_candidates: ["apl_v10"]\n'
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
