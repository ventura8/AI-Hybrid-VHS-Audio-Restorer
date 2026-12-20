"""Regression tests for the evidence used to ship a two-pass screen."""

import json
from pathlib import Path

import pytest
import yaml

from scripts import confirm_two_pass_presets as driver
from scripts import report_two_pass_confirmation as report
from scripts import score_reference
from tests.unit.confirm_presets_fakes import build_world
from tests.unit.test_confirm_two_pass_presets_run import _ctx, _joined_root, _machine
from tests.unit.test_report_two_pass_confirmation import _clean_run, _ships


@pytest.fixture(name="screen")
def _screen(tmp_path, monkeypatch):
    world = build_world(tmp_path)
    _machine(monkeypatch, world)
    return _ctx(world)


def _baseline(ctx, args):
    kind = driver.rv2_kind(ctx)
    multi, _, side = driver.prepare_set(ctx, kind, "none", [], ctx.work, args.max_clips)
    return side["S"](multi[0])


@pytest.mark.parametrize("joined", [False, True])
@pytest.mark.parametrize("change", ["excerpt", "source_wav", "revision", "config"])
def test_baseline_tracks_the_fixture_and_incumbent(screen, tmp_path, joined, change):
    ctx, args = screen
    if joined:
        ctx.rv2_root = _joined_root(tmp_path)
    before = _baseline(ctx, args)
    kind = driver.rv2_kind(ctx)
    row = driver.source_manifest(ctx, kind)["excerpts"][0]
    _change(ctx, kind, row, change)
    after = _baseline(ctx, args)
    assert after != before
    if change in ("excerpt", "source_wav"):
        staged = after.parents[3] / "excerpts" / row[change]
        assert staged.read_bytes() == b"replacement"


def _change(ctx, kind, row, change):
    if change == "revision":
        ctx.rev = "other"
        ctx.checked = False
    elif change == "config":
        with (ctx.incumbent / "config.yaml").open("a", encoding="utf-8") as handle:
            handle.write("other: true\n")
    else:
        source = driver.source_dir(ctx, kind) / "excerpts" / row[change]
        replacement = source.with_suffix(".new")
        replacement.write_bytes(b"replacement")
        replacement.replace(source)


@pytest.mark.parametrize("option", ["only", "max_clips", "split"])
def test_partial_manifest_cannot_prove_an_empty_reference(screen, option):
    ctx, args = screen
    if option == "split":
        ctx.split = _other_half("mid00azimuthm15")
    else:
        setattr(args, option, ("one",) if option == "only" else 1)
    driver.step_rv2(ctx, ctx.work, "none", [], args)
    assert report.read_rv2(ctx.work / "rv2_reference.json") is None


def _other_half(name):
    return next(s for s in driver.feature_settings.SPLITS if not driver.feature_settings.in_half(name, s))


def test_all_single_requires_current_proof_for_a_member(screen):
    ctx, args = screen
    path = driver.source_dir(ctx, "rv2") / "manifest.json"
    manifest = driver.source_manifest(ctx, "rv2")
    manifest["excerpts"] = manifest["excerpts"][:1]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    driver.step_rv2(ctx, ctx.work, "none", [], args)
    reference = ctx.work / "rv2_reference.json"
    assert report.read_rv2(reference) == (0, 0.0, 0.0)
    proof = ctx.work / "rv2_skip_proof.json"
    original = json.loads(proof.read_text(encoding="utf-8"))
    for edit in ({"key": None}, {"key": {"rev": "old"}}, {"clip": "other.mkv"}):
        proof.write_text(json.dumps({**original, **edit}), encoding="utf-8")
        assert report.read_rv2(reference) is None


@pytest.mark.parametrize("fault", ["empty", "short", "extra", "summary", "trips"])
def test_heldout_requires_matching_evidence(tmp_path, fault):
    run = _clean_run(tmp_path, heldout=True)
    path = run / "heldout_verdict.json"
    data = report.read_local(path)
    if fault == "trips":
        (run / "heldout_confirm_trips.txt").write_text("P speech trips 0 material 0 / 4 {}\n# step complete\n", encoding="utf-8")
    elif fault == "summary":
        data["summary"]["of"] = 6
    else:
        data["rows"] = {f"h{i}": {"trips": {}, "hiss": {}} for i in range({"empty": 0, "short": 4, "extra": 6}[fault])}
    path.write_text(json.dumps(data), encoding="utf-8")
    assert "does not ship" in _ships(run)


@pytest.mark.parametrize("kind", ["rv2", "rv2joined"])
def test_full_reference_can_ship_but_partial_selection_cannot(screen, tmp_path, kind):
    ctx, args = screen
    run = _clean_run(tmp_path)
    if kind == "rv2joined":
        ctx.rv2_root = _joined_root(tmp_path)
    driver.step_rv2(ctx, run, "none", [], args)
    assert _ships(run) == "Verdict: ships."
    args.only = ("one",)
    driver.step_rv2(ctx, run, "none", [], args)
    assert "does not ship" in _ships(run)
    assert "all one-scene inputs identical" not in report.report([run])


def test_nonempty_reference_cannot_hide_a_missing_member(screen, tmp_path):
    ctx, args = screen
    run = _clean_run(tmp_path)
    args.only = ("mid00azimuthm15",)
    driver.step_rv2(ctx, run, "none", [], args)
    assert "rv2 manifest coverage incomplete" in _ships(run)


def test_same_count_with_a_substituted_heldout_row_never_ships(tmp_path):
    run = _clean_run(tmp_path, heldout=True)
    path = run / "heldout_verdict.json"
    data = report.read_local(path)
    data["rows"]["other"] = data["rows"].pop("h0")
    path.write_text(json.dumps(data), encoding="utf-8")
    assert "held-out verdict coverage incomplete" in _ships(run)


@pytest.mark.parametrize("rerun", [False, True])
def test_no_aligned_joined_pairs_block_an_otherwise_shipping_run(screen, tmp_path, monkeypatch, rerun):
    ctx, args = screen
    run = _clean_run(tmp_path)
    ctx.rv2_root = _joined_root(tmp_path)
    if rerun:
        driver.step_rv2(ctx, run, "none", [], args)
    assert _ships(run) == "Verdict: ships."
    monkeypatch.setattr(score_reference, "score_pair", lambda *_: {"alignment": {"status": "abstained"}})
    driver.step_rv2(ctx, run, "none", [], args)
    assert ctx.step_failures == ["rv2joined scored 0/1"]
    assert "no rv2joined count" in _ships(run)


@pytest.mark.parametrize("alignment", [None, {}, {"status": "legacy"}, {"status": "abstained"}])
def test_missing_or_unsuccessful_alignment_never_counts(alignment):
    score = {"lsd_db": 0.0, "residual_noise_db": 0.0}
    pair = {"S": {**score, "alignment": {"status": "ok"}}, "P": {**score, "alignment": alignment}}
    assert not driver.aligned_pair(pair)


def test_interrupted_joined_rerun_cannot_reuse_old_results(screen, tmp_path, monkeypatch):
    ctx, args = screen
    run = _clean_run(tmp_path)
    ctx.rv2_root = _joined_root(tmp_path)
    driver.step_rv2(ctx, run, "none", [], args)
    assert _ships(run) == "Verdict: ships."
    monkeypatch.setattr(driver, "prepare_set", _interrupt)
    with pytest.raises(InterruptedError):
        driver.step_rv2(ctx, run, "none", [], args)
    assert "does not ship" in _ships(run)


def _interrupt(*_args, **_kwargs):
    raise InterruptedError


@pytest.mark.parametrize("kind", ["ia", "rv2", "rv2joined", "local"])
@pytest.mark.parametrize("change", ["checkout", "override"])
def test_scene_counts_follow_segmentation_settings(screen, tmp_path, monkeypatch, kind, change):
    ctx, _ = screen
    if kind == "rv2joined":
        ctx.rv2_root = _joined_root(tmp_path)
    seen = []

    def recount(_ctx, cmd, *_args, env=None):
        record, cache, listing = cmd[-3:]
        seen.append((record, cache))
        config = Path(env["AI_RESTORE_CONFIG"]) if env else ctx.candidate / "config.yaml"
        settings = yaml.safe_load(config.read_text(encoding="utf-8"))
        driver.scenes_main(record, cache, listing, lambda *_: 2 if settings.get("two_pass_event_max_s") == 2.5 else 1)

    monkeypatch.setattr(driver, "run", recount)
    monkeypatch.setattr(driver, "renders", lambda *_: {})
    monkeypatch.setattr(driver, "prove_skip", lambda *_: True)
    _one_scene(ctx, kind)
    assert _one_scene(ctx, kind)
    _change_segmentation(ctx, change)
    assert not _one_scene(ctx, kind)
    assert seen[0] == seen[1] != seen[2]


def _change_segmentation(ctx, change):
    if change == "override":
        ctx.features = driver.feature_settings.Features(["two_pass_event_max_s=2.5"], known={"two_pass_event_max_s"})
    else:
        with (ctx.candidate / "config.yaml").open("a", encoding="utf-8") as handle:
            handle.write("two_pass_event_max_s: 2.5\n")


def _one_scene(ctx, kind):
    if kind == "local":
        return driver.night_scene_counts(ctx, ["000_tape"], "local")["000_tape"] == 1
    _, single, _ = driver.prepare_set(ctx, kind, "none", [], ctx.work, 0)
    return bool(single)
