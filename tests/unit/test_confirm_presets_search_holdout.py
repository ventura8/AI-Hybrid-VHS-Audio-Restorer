"""The confirmation driver's search settings, CRLF scene listings and the held-out step."""

import json

import pytest
import yaml

from scripts import confirm_presets_holdout as holdout
from scripts import confirm_presets_search as search
from scripts import confirm_two_pass_presets as driver
from scripts import report_two_pass_confirmation as reporter
from tests.unit.confirm_presets_fakes import FakeMachine, build_world, fake_run
from tests.unit.test_report_two_pass_confirmation import _clean_run, _ships

CONFIG = (
    "a: 1\ntwo_pass_candidates: []\n# the search\ntwo_pass_search: false\n"
    "two_pass_search_knobs:\n  cathar:\n    - key: x\n      grid: [1.0, 2.0]\n\n# next\nb: 2\n"
)
KNOBS = {"auto_pure_linear": [{"key": "pause_floor_fill_db", "grid": [18.0, 24.0]}]}


def test_search_off_keeps_the_text_and_tag():
    off = search.Search()
    assert (off.overrides(), off.tag(), search.apply(CONFIG, off)) == ({}, "", CONFIG)
    assert search.load_knobs(None) is None


def test_search_sets_the_line_and_the_block(tmp_path):
    (tmp_path / "config.yaml").write_text(CONFIG, encoding="utf-8")
    plain = yaml.safe_load(driver.config_text(tmp_path, ["p"], search.Search(True)))
    assert plain["two_pass_search"] is True
    assert plain["two_pass_search_knobs"] == {"cathar": [{"key": "x", "grid": [1.0, 2.0]}]}
    text = driver.config_text(tmp_path, [], search.Search(knobs=KNOBS))
    loaded = yaml.safe_load(text)
    assert loaded["two_pass_search_knobs"] == KNOBS
    assert loaded["b"] == 2
    assert "# next" in text
    assert search.Search(True).tag() == "search"
    assert search.Search(knobs=KNOBS).tag().startswith("search-")


def test_search_refuses_a_config_without_its_keys():
    with pytest.raises(SystemExit, match="no two_pass_search line"):
        search.apply("a: 1\n", search.Search(True))
    with pytest.raises(SystemExit, match="block"):
        search.apply("two_pass_search: false\n", search.Search(knobs=KNOBS))


def test_knobs_file_is_checked(tmp_path):
    good, bad = tmp_path / "k.yaml", tmp_path / "bad.yaml"
    good.write_text(yaml.safe_dump(KNOBS), encoding="utf-8")
    bad.write_text("- 1\n", encoding="utf-8")
    assert search.load_knobs(good) == KNOBS
    with pytest.raises(SystemExit, match="expected a mapping"):
        search.load_knobs(bad)
    args = driver.parse_args(["--search-knobs", str(good)])
    assert search.from_args(args).overrides() == {"two_pass_search": True, "two_pass_search_knobs": KNOBS}


def test_grid_and_folder_carry_the_search(tmp_path):
    ctx = driver.Context(driver.parse_args(["--search", "--incumbent-repo", str(tmp_path), "--work-root", str(tmp_path)]))
    grid = yaml.safe_load(driver.grid_file(ctx, tmp_path, "rv2_presets", []).read_text(encoding="utf-8"))
    assert grid["variants"]["auto"]["rv2_presets"] == {"two_pass_candidates": [], "two_pass_search": True}
    assert yaml.safe_load(driver.grid_file(ctx, tmp_path, "rv2_incumbent", None).read_text(encoding="utf-8"))["variants"] == {
        "auto": {"rv2_incumbent": {}}
    }
    assert driver.out_folder(tmp_path, [], False, "search") == ("none_search", tmp_path / "none_search")
    assert driver.out_folder(tmp_path, ["a"], True, "search") == ("a_search", tmp_path / "a_search_dry")


def test_scenes_main_strips_crlf_and_recounts_errors(tmp_path, capsys):
    listing, out = tmp_path / "list.txt", tmp_path / "counts.json"
    listing.write_bytes(b"a/one.mp4\r\na/two.mp4\r\n")
    out.write_text(json.dumps({"one": 1, "two": "error exit -22"}), encoding="utf-8")
    seen = []

    def counter(video, _cache):
        seen.append(video)
        return 3

    assert driver.scenes_main(out, tmp_path / "cache", listing, counter) == {"one": 1, "two": 3}
    assert seen == ["a/two.mp4"]
    assert json.loads(capsys.readouterr().out) == {"inputs": 2, "multi": 1}


def _holdout_world(tmp_path, monkeypatch, names=("h1", "h2")):
    world = build_world(tmp_path)
    fake_run(monkeypatch, FakeMachine(world))
    root = tmp_path / "holdout"
    (root / "src").mkdir(parents=True)
    (root / "incumbent").mkdir()
    for name in names:
        (root / "src" / f"{name}.mkv").write_bytes(b"src")
    (root / "incumbent" / "h1_Auto_Cleaned.mkv").write_bytes(b"audio")
    (root / "inputs.json").write_text(json.dumps({n: f"r/{n}.mp4" for n in names}), encoding="utf-8")
    world["work"].mkdir(exist_ok=True)
    argv = ["--incumbent-repo", str(world["incumbent"]), "--night-root", str(world["night"]), "--work-root", str(world["work"])]
    args = driver.parse_args([*argv, "--holdout-root", str(root), "--steps", "holdout"])
    ctx = driver.Context(args)
    ctx.candidate = world["incumbent"]
    return ctx, args, world


def test_holdout_scores_what_it_has_and_counts_the_rest(tmp_path, monkeypatch):
    ctx, args, world = _holdout_world(tmp_path, monkeypatch)
    out = world["work"] / "none"
    out.mkdir()
    holdout.step_holdout(ctx, out, [], args)
    assert json.loads((out / "heldout_summary.json").read_text(encoding="utf-8"))["expected"] == 2
    assert json.loads((out / "heldout_verdict.json").read_text(encoding="utf-8"))["summary"]["scored"] == 1
    assert (out / "heldout_confirm_trips.txt").exists()
    assert "heldout: h2 missing (S False, P True)" in (world["work"] / "confirm.log").read_text(encoding="utf-8")


def test_holdout_names_narrow(tmp_path):
    (tmp_path / "inputs.json").write_text(json.dumps({"a": 1, "b": 2, "c": 3}), encoding="utf-8")
    assert holdout.holdout_names(tmp_path) == ["a", "b", "c"]
    assert holdout.holdout_names(tmp_path, "b") == ["b"]
    assert holdout.holdout_names(tmp_path, None, 2) == ["a", "b"]


def test_main_dispatches_the_holdout_step(tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr(holdout, "step_holdout", lambda *a: ran.append(a))
    monkeypatch.setattr(driver, "busy", lambda: [])
    monkeypatch.setattr(driver, "IDLE_RECHECK_S", 0)
    (tmp_path / "config.yaml").write_text("process_mode: auto\n", encoding="utf-8")
    driver.main(["--steps", "holdout", "--search", "--work-root", str(tmp_path), "--incumbent-repo", str(tmp_path)])
    assert len(ran) == 1
    assert (tmp_path / "none_search").is_dir()


def test_heldout_missing_score_prevents_done(tmp_path, monkeypatch):
    ctx, args, _ = _holdout_world(tmp_path, monkeypatch)
    holdout.step_holdout(ctx, ctx.work, [], args)
    with pytest.raises(SystemExit):
        driver.stop_on_render_failures(ctx)


def test_changed_incumbent_rescores_without_rerendering(tmp_path, monkeypatch):
    ctx, args, world = _holdout_world(tmp_path, monkeypatch, ("h1",))
    holdout.step_holdout(ctx, ctx.work, [], args)
    machine = fake_run(monkeypatch, FakeMachine(world))
    holdout.step_holdout(ctx, ctx.work, [], args)
    assert not any("--report" in cmd for cmd in machine.calls)
    (tmp_path / "holdout" / "incumbent" / "h1_Auto_Cleaned.mkv").write_bytes(b"other")
    holdout.step_holdout(ctx, ctx.work, [], args)
    assert sum("--report" in cmd for cmd in machine.calls) == 1
    assert len(list(ctx.work.glob("heldout_cand_*"))) == 1


def test_lost_incumbent_invalidates_heldout_score(tmp_path, monkeypatch):
    ctx, args, _ = _holdout_world(tmp_path, monkeypatch, ("h1",))
    holdout.step_holdout(ctx, ctx.work, [], args)
    monkeypatch.setattr(holdout.mode_settings, "holdout_incumbent", lambda _ctx: "missing")
    holdout.step_holdout(ctx, ctx.work, [], args)
    assert not (ctx.work / "heldout_verdict.json").exists()
    assert "heldout" in reporter.run_counts(ctx.work, False)
    with pytest.raises(SystemExit):
        driver.stop_on_render_failures(ctx)


def _clean_trips(_ctx, _reports, path):
    path.write_text("P speech trips 0 material 0 / 5 {}\n# step complete\n", encoding="utf-8")
    return 0


def _interrupt(*_args, **_kwargs):
    raise InterruptedError


def _shipping_holdout(tmp_path, monkeypatch):
    names = [f"h{i}" for i in range(5)]
    ctx, args, _ = _holdout_world(tmp_path, monkeypatch, names)
    root = tmp_path / "holdout"
    for name in names:
        (root / "incumbent" / f"{name}_Auto_Cleaned.mkv").write_bytes(b"audio")
    run = _clean_run(tmp_path)
    monkeypatch.setattr(driver, "confirm_trips", _clean_trips)
    holdout.step_holdout(ctx, run, [], args)
    assert _ships(run) == "Verdict: ships."
    return ctx, args, run


@pytest.mark.parametrize("change", ["manifest", "incumbent", "unchanged", "tabulation"])
def test_heldout_rerun_invalidates_completion_before_work(tmp_path, monkeypatch, change):
    ctx, args, run = _shipping_holdout(tmp_path, monkeypatch)
    _change_holdout(tmp_path / "holdout", change)
    monkeypatch.setattr(driver, "confirm_trips" if change == "tabulation" else "render_folder", _interrupt)
    with pytest.raises(InterruptedError):
        holdout.step_holdout(ctx, run, [], args)
    assert "does not ship" in _ships(run)


def _change_holdout(root, change):
    if change == "manifest":
        (root / "inputs.json").write_text(json.dumps({f"other{i}": i for i in range(5)}), encoding="utf-8")
    elif change == "incumbent":
        (root / "incumbent" / "h1_Auto_Cleaned.mkv").write_bytes(b"replacement")
