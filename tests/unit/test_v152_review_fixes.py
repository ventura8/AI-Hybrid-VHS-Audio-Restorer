"""v1.5.2 review fixes: the control-table learner walks each sign alone, a pre-`seeded` state resumes without the seed
round, the skip regex takes any extension, and the release dry run refuses a version that is not semver."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import yaml

from scripts import confirm_presets_skips as skips
from scripts import learn_control_table as learn
from scripts import tune_control_curves as tcc

ROOT = Path(__file__).resolve().parents[2]


def _entry(level, margin=1.0, pure=True, blocked=()):
    return {"offsets": {"fill_db": level}, "margin": margin, "pure": pure, "blocked": list(blocked)}


def _many(level, count=3, **kwargs):
    return [_entry(level, **kwargs) for _ in range(count)]


def test_a_refused_negative_level_does_not_block_a_positive_one():
    entries = _many(-0.25, margin=-1.0) + _many(0.5)
    assert learn.knob_choice(entries, "fill_db", 3)["offset"] == 0.5


def test_a_positive_then_a_stronger_negative_level_never_returns_the_negative():
    entries = _many(0.25) + _many(-0.5, margin=-1.0)
    assert learn.knob_choice(entries, "fill_db", 3)["offset"] == 0.25


def test_a_block_seen_only_on_non_pure_evidence_refuses_that_level_and_past():
    entries = _many(1.0) + _many(2.0) + _many(3.0) + [_entry(2.0, pure=False, blocked=["hiss_pump_db"])]
    choice = learn.knob_choice(entries, "fill_db", 3)
    assert choice["offset"] == 1.0 and "hiss_pump_db" in choice["bound"]


def test_a_block_between_pure_levels_refuses_the_stronger_ones():
    entries = _many(1.0) + _many(3.0) + [_entry(2.0, pure=False, blocked=["hiss_pump_db"])]
    assert learn.knob_choice(entries, "fill_db", 3)["offset"] == 1.0


def test_both_signs_accepted_holds_the_knob_at_zero():
    choice = learn.knob_choice(_many(0.5) + _many(-0.5), "fill_db", 3)
    assert choice["offset"] == 0.0 and "both signs" in choice["bound"]


def _stub_prepare(monkeypatch):
    monkeypatch.setattr(tcc.loop.tune, "load_grid", lambda path: {"ranking": {}})
    monkeypatch.setattr(tcc.loop, "loop_floors", lambda args: None)
    monkeypatch.setattr(tcc.loop.guards_mod, "loop_guards", lambda *a: None)
    monkeypatch.setattr(tcc.loop.judging, "veto_floors", lambda floors: None)
    monkeypatch.setattr(tcc.loop.scoring, "resolve_families", lambda families, grid, gates: families)
    monkeypatch.setattr(tcc.loop.corpus, "guard_from_args", lambda *a: None)


def _prepared(tmp_path, rounds):
    saved = {"incumbent": {}, "rounds": rounds, "candidates": {}, "cell": 2, "quiet": 0}
    (tmp_path / "state.json").write_text(json.dumps(saved), encoding="utf-8")
    return tcc._prepare(SimpleNamespace(grid=None, families=(), gates=None, start="{}"), tmp_path)


def test_a_state_mid_search_from_before_seeded_skips_the_seed_round(monkeypatch, tmp_path):
    _stub_prepare(monkeypatch)
    assert _prepared(tmp_path, [{"cell": ["speech", "loud"]}])["seeded"] is True


def test_a_state_without_rounds_from_before_seeded_still_seeds(monkeypatch, tmp_path):
    _stub_prepare(monkeypatch)
    assert _prepared(tmp_path, [])["seeded"] is False


def test_the_skip_line_matches_any_extension_but_not_another_name(tmp_path):
    log = tmp_path / "log.txt"
    log.write_text("[Skip] a.mp4: x; nothing to restore\n[Skip] b.MPG: nothing to restore\n[Skip] ab.mkv: nothing to restore\n")
    assert skips.skipped_names(log, ["a", "b", "c"]) == ["a", "b"]


def _dry_run_scripts():
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8"))
    steps = [step for job in workflow["jobs"].values() for step in job.get("steps", [])]
    return [step["run"] for step in steps if '"${DRY_RUN}" = "true"' in step.get("run", "")]


def test_every_dry_run_refuses_a_version_that_is_not_semver():
    scripts = _dry_run_scripts()
    assert len(scripts) == 3
    for script in scripts:
        branch = script.split('if [ "${DRY_RUN}" = "true" ]; then', 1)[1].split("elif", 1)[0]
        assert re.search(r'\[\[ "\$\{VER\}" =~ \^\[0-9\]\+', branch) and "exit 1" in branch
        assert branch.index("exit 1") < branch.index('TAG="v${VER}"')
