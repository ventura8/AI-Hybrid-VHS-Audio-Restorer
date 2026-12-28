"""v1.5.2 review fixes for control tables, campaign identity, skip logs and release versions."""

import json
import re
from pathlib import Path

import pytest
import yaml

from scripts import confirm_presets_skips as skips
from scripts import learn_control_table as learn
from scripts import tune_control_curves as tcc
from tests.unit.test_campaign_tuning import _campaign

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
    assert choice["offset"] == 1.0
    assert "hiss_pump_db" in choice["bound"]


def test_a_block_between_pure_levels_refuses_the_stronger_ones():
    entries = _many(1.0) + _many(3.0) + [_entry(2.0, pure=False, blocked=["hiss_pump_db"])]
    assert learn.knob_choice(entries, "fill_db", 3)["offset"] == 1.0


def test_both_signs_accepted_holds_the_knob_at_zero():
    choice = learn.knob_choice(_many(0.5) + _many(-0.5), "fill_db", 3)
    assert choice["offset"] == 0.0
    assert "both signs" in choice["bound"]


@pytest.mark.parametrize("rounds", [[], [{"cell": ["speech", "loud"]}]], ids=["before-seeding", "mid-search"])
def test_pre_seeded_state_without_campaign_identity_is_refused(monkeypatch, tmp_path, rounds):
    argv = _campaign(tmp_path, monkeypatch)
    saved = {"incumbent": {}, "rounds": rounds, "candidates": {}, "cell": 2, "quiet": 0}
    folder = tmp_path / "apl"
    folder.mkdir()
    path = folder / "state.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(SystemExit, match="saved campaign inputs differ or are unknown, use a fresh --out"):
        tcc.main(argv)
    tcc.loop.run_and_judge.assert_not_called()
    assert json.loads(path.read_text(encoding="utf-8")) == saved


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
        assert (bool(re.search(r'\[\[ "\$\{VER\}" =~ \^\[0-9\]\+', branch)), ("exit 1" in branch)) == (True, True)
        assert branch.index("exit 1") < branch.index('TAG="v${VER}"')
