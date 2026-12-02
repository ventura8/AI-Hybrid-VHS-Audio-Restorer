"""The two-pass preset confirmation can no longer ship on partial or stale data: fresh step files with a completion
marker, keyed resumes, unread readings as trips, exact fixture matching, untracked code, the stored-render proof and
the candidate's own modules in its tune run."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import confirm_presets_plumbing as plumbing
from scripts import confirm_presets_tally as tally
from scripts import confirm_two_pass_presets as driver
from tests.unit.confirm_presets_fakes import build_world

CONSTRAINT = {"worse": "up", "max_move": 1.0}
GRID = {"constraints": {"dsp.a.output.median": CONSTRAINT, "dsp.b.output.median": CONSTRAINT}, "ranking": {}}


@pytest.fixture(name="ctx")
def _ctx(tmp_path):
    world = build_world(tmp_path)
    world["work"].mkdir()
    args = driver.parse_args(
        ["--incumbent-repo", str(world["incumbent"]), "--night-root", str(world["night"]), "--work-root", str(world["work"])]
    )
    ctx = driver.Context(args)
    ctx.candidate = world["incumbent"]
    return ctx


def _calls(monkeypatch, code=0, stdout=""):
    calls = []

    def fake(cmd, **kwargs):
        calls.append(([str(c) for c in cmd], kwargs))
        return SimpleNamespace(returncode=code, stdout=stdout)

    monkeypatch.setattr(plumbing.subprocess, "run", fake)
    return calls


def test_a_step_file_is_written_fresh_and_marked_only_on_success(ctx, monkeypatch, tmp_path):
    out = tmp_path / "trips.txt"
    out.write_text("P  speech  trips 9 material 9 / 9  {}\n# step complete\n", encoding="utf-8")
    _calls(monkeypatch, code=1)
    assert driver.confirm_trips(ctx, tmp_path / "reports", out) == 1
    assert "material 9" not in out.read_text(encoding="utf-8") and tally.STEP_COMPLETE not in out.read_text(encoding="utf-8")
    _calls(monkeypatch, code=0)
    driver.confirm_trips(ctx, tmp_path / "reports", out)
    assert out.read_text(encoding="utf-8").splitlines()[-1] == tally.STEP_COMPLETE


def test_resume_folders_follow_the_candidate_key():
    base = {"rev": "r", "config_sha256": "c", "candidate": "h"}
    assert tally.key_tag({**base, "candidate_config_sha256": "x"}) != tally.key_tag({**base, "candidate_config_sha256": "y"})
    assert tally.key_tag(base) == tally.key_tag(dict(reversed(list(base.items()))))


def _report(tmp_path, base, new):
    aggregate = {side: {f"dsp.{k}": {"output": {"median": v}} for k, v in values.items()} for side, values in (("S", base), ("P", new))}
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"variants": {side: {"aggregate": agg} for side, agg in aggregate.items()}}), encoding="utf-8")
    return path


def test_a_reading_the_candidate_lost_is_a_trip_and_one_neither_reads_is_reported(tmp_path):
    report = _report(tmp_path, {"a": 1.0}, {"a": math.nan})
    trips, _hiss = tally.strict_trips(report, GRID)
    assert trips == {"dsp.a.output.median": [1.0, None]}
    assert tally.unread_both(report, GRID) == ["dsp.b.output.median"]
    assert tally.strict_trips(_report(tmp_path, {"a": 1.0}, {}), GRID)[0] == {"dsp.a.output.median": [1.0, None]}


def test_fixtures_match_exactly_or_stop(tmp_path):
    for name in ("mid00_azimuth_m15", "mid01_speech_m1"):
        (tmp_path / f"{name}_target.wav").write_bytes(b"t")
    targets = tally.fixture_targets(tmp_path, [{"excerpt": "mid00azimuthm15.mkv"}])
    assert list(targets) == ["mid00_azimuth_m15"]
    with pytest.raises(SystemExit, match="mid00azimuth.mkv"):
        tally.fixture_targets(tmp_path, [{"excerpt": "mid00azimuth.mkv"}])


def test_untracked_code_in_the_incumbent_is_refused(ctx, monkeypatch):
    answers = {"ls-files": "modules/stray.py\nnotes.txt\n", "ls-tree": "100644 blob abc\tmodules/a.py\n", "hash-object": "abc\n"}
    monkeypatch.setattr(
        plumbing.subprocess, "run", lambda cmd, **kw: SimpleNamespace(stdout=next(v for k, v in answers.items() if k in cmd))
    )
    assert plumbing.untracked_code(ctx.incumbent) == ["untracked modules/stray.py"]
    with pytest.raises(SystemExit, match="untracked modules/stray.py"):
        plumbing.check_incumbent(ctx)


def test_the_stored_renders_need_a_multi_scene_clip_and_a_clip(ctx, monkeypatch):
    monkeypatch.setattr(driver, "night_scene_counts", lambda c, names, label: {n: 1 for n in names})
    with pytest.raises(SystemExit, match="no multi-scene clip"):
        driver.proof_clips(ctx, "new")
    with pytest.raises(SystemExit, match="no clip to prove"):
        driver._prove_stored(ctx, "fix", [])
    assert driver.PROOF_CLIPS["fix"] == 3


def test_the_candidates_tune_run_imports_its_own_modules(ctx, monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(driver, "run", lambda c, cmd, cwd, out, progress=None, env=None: seen.update(cwd=cwd, env=env) or 0)
    row = {"excerpt": "one.mkv", "source_wav": "one.src.wav"}
    candidate = tmp_path / "candidate"
    (candidate / driver.GRID_REL).parent.mkdir(parents=True)
    (candidate / driver.GRID_REL).write_text((ctx.candidate / driver.GRID_REL).read_text(encoding="utf-8"), encoding="utf-8")
    ctx.candidate = candidate
    folder = driver.tune_render(ctx, ("rv2", "P", candidate, "rv2_test", ["x"]), [row], tmp_path)
    assert seen == {"cwd": candidate, "env": {"PYTHONPATH": str(candidate)}}
    assert Path(folder).is_relative_to(candidate / "experiments")
