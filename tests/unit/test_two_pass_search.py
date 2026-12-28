"""The per-group strength search (`modules/two_pass_search.py`, `two_pass.add_search`): mocked renders and verdicts."""

import json
from pathlib import Path

import pytest
import soundfile as sf
import yaml

from modules import config, two_pass
from modules import two_pass_presets as presets
from modules import two_pass_search as search
from modules.ear import judge
from tests.unit.test_two_pass_incumbent import _incumbent_run

pytestmark = [pytest.mark.usefixtures("group_engines"), pytest.mark.usefixtures("renders_by_name")]

HISS = "hiss_prog_excess_db.output.median"
SOFT = "hiss_prog_kept_soft_db.output.median"
FILL = "pause_floor_fill_db"
KNOBS = [{search.KEY: FILL, search.GRID: [12.0, 18.0, 24.0, 30.0]}]


def _verdict(hiss, soft=-10.0):
    return judge.Verdict({HISS: hiss, SOFT: soft}, [], hiss, 0.1)


def _search(landscape, held=None, knobs=None):
    """A search over `knobs` (the fill) whose renders read `landscape(overrides)`; records each evaluated step."""
    calls = []

    def evaluate(overrides):
        calls.append(dict(overrides))
        verdict = landscape(overrides)
        return None if verdict is None else (f"{overrides}", verdict)

    spec = search.Search(knobs or KNOBS, {FILL: 18.0}, held or _verdict(20.0), evaluate)
    return spec, calls


def test_the_search_climbs_a_monotone_landscape_to_its_best():
    spec, calls = _search(lambda o: _verdict(20.0 - 0.5 * o.get(FILL, 18.0)))
    state = search.run(spec, "shipped", _verdict(11.0))
    assert (state.overrides, state.verdict.readings[HISS], search.final_text(state)) == ({FILL: 30.0}, 5.0, "pause_floor_fill_db 30")
    assert state.notes[0] == "pause_floor_fill_db 18 -> 24 won (dist 11.0 -> 8.0)"
    # The second pass asks 24 again from 30 (`SearchSteps` memoizes it in a run; this landscape does not).
    assert [calls.count({FILL: value}) for value in (12.0, 24.0, 30.0)] == [1, 2, 1]


def test_a_step_that_moves_a_guard_against_the_incumbent_stops_the_knob():
    # Against the best (-10.04) the step's -10.08 moves 0.04, inside max_move 0.05; against the incumbent (-10.0) 0.08.
    spec, _calls = _search(lambda o: _verdict(1.0, -10.08) if o.get(FILL) == 24.0 else None, held=_verdict(20.0, -10.0))
    state = search.run(spec, "shipped", _verdict(11.0, -10.04))
    assert (state.overrides, state.path, search.final_text(state)) == ({}, "shipped", "shipped")
    assert judge.prefer_over(_verdict(11.0, -10.04), {"step": _verdict(1.0, -10.08)}) == "step"
    assert state.notes == ["pause_floor_fill_db 18 -> 24 moved hiss_prog_kept_soft_db"]


def test_a_tie_never_moves():
    spec, calls = _search(lambda o: _verdict(11.0))
    state = search.run(spec, "shipped", _verdict(11.0))
    assert state.overrides == {}
    assert sorted(c[FILL] for c in calls) == [12.0, 24.0]
    assert "pause_floor_fill_db 18 -> 24 no win" in state.notes


def test_why_not_names_a_tripped_guard_and_a_move_against_the_best():
    spec, _calls = _search(lambda o: None)
    state = search.State({}, "x", _verdict(11.0, -10.0))
    tripped = judge.Verdict({HISS: 1.0, SOFT: -10.0}, ["k.output.median"], 1.0, 0.1)
    assert search._why_not(spec, state, tripped) == "trips k"
    loose = search.Search(KNOBS, {}, judge.Verdict({}, [], 20.0, 0.1), None)
    assert search._why_not(loose, state, _verdict(1.0, -10.2)) == "moved hiss_prog_kept_soft_db against the best"


def test_neighbours_and_the_name():
    found = [search.neighbours([1.0, 2.0, 3.0], 2.0), search.neighbours([1.0, 2.0], 2.5), search.neighbours([1.0, 2.0], 0.5)]
    assert found == [{-1: 1.0, 1: 3.0}, {-1: 2.0}, {1: 1.0}]
    assert [search.search_name("auto_pure_linear"), search.search_name("cathar")] == ["search_apl", "search_cathar"]


def test_search_keeps_a_quoted_numeric_setting_after_config_parsing():
    defaults = dict(config.CONFIG)
    config._apply_user_config(defaults, {FILL: "18", "two_pass_search_knobs": {search.APL: KNOBS}})
    assert defaults[FILL] == 18.0
    assert defaults["two_pass_search_knobs"] == {search.APL: KNOBS}


def test_search_rejects_a_numeric_grid_for_a_text_setting(capsys):
    raw = [{"key": "sync_method", "grid": [0, 1]}, *KNOBS]
    defaults = {"sync_method": "shift", FILL: 18.0, "two_pass_search_knobs": {search.APL: raw}}
    search.normalize(defaults, set(defaults))
    assert defaults["two_pass_search_knobs"] == {search.APL: KNOBS}
    assert "sync_method" in capsys.readouterr().out


def test_search_keeps_boolean_setting_with_binary_grid(capsys):
    defaults = dict(config.CONFIG)
    knobs = {search.APL: [{"key": "enable_pause_floor", "grid": [0, 1]}]}
    config._apply_user_config(defaults, {"two_pass_search": True, "two_pass_search_knobs": knobs})
    assert defaults["two_pass_search_knobs"] == {search.APL: [{"key": "enable_pause_floor", "grid": [0.0, 1.0]}]}
    assert not capsys.readouterr().out


def test_search_evaluates_false_for_boolean_setting_from_true():
    defaults = dict(config.CONFIG)
    knobs = [{"key": "enable_pause_floor", "grid": [0.0, 1.0]}]
    seen = []

    def evaluate(overrides):
        seen.append(dict(overrides))
        return ("off", _verdict(5.0)) if overrides["enable_pause_floor"] == 0.0 else ("on", _verdict(10.0))

    spec = search.Search(knobs, defaults, _verdict(20.0), evaluate)
    state = search.run(spec, "on", _verdict(10.0))
    assert seen[0] == {"enable_pause_floor": 0.0}
    assert state.overrides == {"enable_pause_floor": 0.0}
    assert config._coerce_bool(state.overrides["enable_pause_floor"], "enable_pause_floor", True) is False


def test_search_rejects_non_binary_grid_for_boolean_setting(capsys):
    raw = [{"key": "enable_pause_floor", "grid": [0, 2]}, *KNOBS]
    defaults = {"enable_pause_floor": True, FILL: 18.0, "two_pass_search_knobs": {search.APL: raw}}
    search.normalize(defaults, set(defaults))
    assert defaults["two_pass_search_knobs"] == {search.APL: KNOBS}
    assert "enable_pause_floor" in capsys.readouterr().out


def test_the_knob_table_is_validated(capsys):
    known = {FILL, "cathar_alpha", "two_pass_enable"}
    assert search.normalize_knobs(None, known) == search.normalize_knobs("x", known) == search.default_knobs()
    raw = {
        "auto_pure_linear": [
            {"key": FILL, "grid": [24, 12, 24]},
            {"key": FILL, "grid": [1]},
            {"key": "nope", "grid": [1]},
            {"key": "two_pass_enable", "grid": [1]},
            {"key": "cathar_alpha", "grid": []},
            {"key": "cathar_alpha", "grid": [True]},
            {"key": "cathar_alpha", "grid": "1"},
            "bad",
        ],
        "cathar": "bad",
        "vhs_native": [],
    }
    assert search.normalize_knobs(raw, known) == {"auto_pure_linear": [{"key": FILL, "grid": [12.0, 24.0]}], "cathar": []}
    out = capsys.readouterr().out
    assert [out.count("unknown engine 'vhs_native'"), out.count("not a list"), out.count("invalid knob")] == [1, 1, 6]
    defaults = {"two_pass_search_knobs": None}
    search.normalize(defaults, known)
    assert defaults["two_pass_search_knobs"] == search.default_knobs()


def test_the_shipped_config_matches_the_shipped_table_and_is_off():
    data = yaml.safe_load((presets.repo_root() / "config.yaml").read_text(encoding="utf-8"))
    assert data["two_pass_search"] is False
    assert config.TWO_PASS_SEARCH is False
    assert data["two_pass_search_knobs"] == search.default_knobs() == config.TWO_PASS_SEARCH_KNOBS


def test_search_keys_leave_the_render_digest_alone(monkeypatch):
    before = two_pass.config_digest()
    monkeypatch.setitem(two_pass.cfg.CONFIG, "two_pass_search", True)
    assert two_pass.config_digest() == before


def _fill_child():
    """A child that names its render by the overlay's fill (`fill_<dB>`), for the judge that reads by stem."""

    def child(source, preset_dir, _engine, _strategy, overlay_path, _stage_cache):
        fill = yaml.safe_load(Path(overlay_path).read_text(encoding="utf-8"))[FILL]
        out = Path(preset_dir) / f"fill_{fill:g}.wav"
        data, rate = sf.read(str(source))
        sf.write(str(out), data, rate, subtype="FLOAT")
        return out

    return child


def _search_on(monkeypatch):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_SEARCH", True)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_SEARCH_KNOBS", {"auto_pure_linear": KNOBS})
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_PRESET_MIN_S", 0.0)
    monkeypatch.setitem(two_pass.cfg.CONFIG, FILL, 18.0)
    monkeypatch.setattr(presets, "run_child", _fill_child())


def test_the_search_result_joins_the_gate(tmp_path, monkeypatch, capsys):
    values = {"incumbent": 2.0, "auto_pure_linear": 1.5, "fill_24": 0.8, "fill_30": 0.2}
    _search_on(monkeypatch)
    _restored, groups = _incumbent_run(tmp_path, monkeypatch, values)
    assert [group["engine"] for group in groups] == ["search_apl", "search_apl"]
    out = capsys.readouterr().out
    assert "[Two-pass] Search group 1 (auto_pure_linear): pause_floor_fill_db 18 -> 24 won" in out
    assert "final pause_floor_fill_db 30" in out


@pytest.mark.parametrize("engine", [presets.APL, presets.CATHAR])
def test_successful_search_preserves_a_same_named_preset(monkeypatch, engine):
    name = search.search_name(engine)
    monkeypatch.setattr(config, "TWO_PASS_CANDIDATES", [name])
    monkeypatch.setattr(config, "TWO_PASS_SEARCH_KNOBS", {engine: KNOBS})
    group = two_pass.Group(("test",), [], renders={engine: "shipped", name: "preset"}, strategies={engine: {}, name: {"preset": True}})
    monkeypatch.setattr(search, "judged_one", lambda *_a: ("source", "shipped"))
    monkeypatch.setattr(search, "_judge", lambda *_a: _verdict(2.0))
    monkeypatch.setattr(search.SearchSteps, "evaluate", lambda _self, overrides: ("winner", _verdict(0.5)))
    search.search_engine(group, (), engine, _verdict(2.0))
    assert group.renders[name] == "preset"
    assert group.strategies[name] == {"preset": True}
    assert group.renders[f"{name}.search"] == "winner"


def test_off_by_default_renders_no_step(tmp_path, monkeypatch):
    monkeypatch.setattr(presets, "run_child", lambda *a: pytest.fail("child ran"))
    _restored, groups = _incumbent_run(tmp_path, monkeypatch, {"incumbent": 2.0, "auto_pure_linear": 0.2})
    assert [group["engine"] for group in groups] == ["auto_pure_linear", "auto_pure_linear"]
    assert not list((tmp_path / "two_pass").glob("group_*/preset_search_*"))


def test_a_short_group_is_not_searched(tmp_path, monkeypatch, capsys):
    _search_on(monkeypatch)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_PRESET_MIN_S", 15.0)
    monkeypatch.setattr(presets, "run_child", lambda *a: pytest.fail("child ran"))
    _incumbent_run(tmp_path, monkeypatch, {"incumbent": 2.0, "auto_pure_linear": 0.2})
    assert capsys.readouterr().out.count("Search skipped: the group's judged span") == 2


def test_a_cluster_judged_group_is_not_searched(monkeypatch):
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_SEARCH", True)
    monkeypatch.setattr(two_pass, "judged_with_cluster", lambda _g, _r: True)
    assert not search.search_wanted(two_pass.Group(("k",), []), 100)


def _group(tmp_path, engine="auto_pure_linear"):
    source = tmp_path / "group_00" / "source.wav"
    source.parent.mkdir()
    sf.write(str(source), [0.0] * 400, 100, subtype="FLOAT")
    group = two_pass.Group(("k",), [], pieces=[(0, 400, 0)], engine=engine)
    group.strategies[engine] = {"mode": engine}
    return group, source


def test_resume_reuses_a_stamped_step(tmp_path, monkeypatch):
    from modules import two_pass_reuse, utils

    group, source = _group(tmp_path)
    runs = []

    def child(cmd, **_kwargs):
        runs.append(cmd)
        out = Path(cmd[4]) / "out.wav"
        sf.write(str(out), [0.0] * 400, 100, subtype="FLOAT")
        (Path(cmd[4]) / presets.RESULT_NAME).write_text(str(out), encoding="utf-8")
        engine_dir = out.parent / cmd[5]
        engine_dir.mkdir(exist_ok=True)
        two_pass_reuse.write_marker(engine_dir, two_pass_reuse.digest(out.parent, cmd[5], presets.load_strategy(cmd[6])), True)

    monkeypatch.setattr(utils, "run_command_with_progress", child)
    monkeypatch.setattr(judge, "judge", lambda _s, _r: _verdict(1.0))
    where = (source, source.parent, 100)
    first = search.SearchSteps(group, where, "auto_pure_linear").evaluate({FILL: 24.0})
    assert (first[0].parent.name[:18], len(runs)) == ("preset_search_apl_", 1)
    again = search.SearchSteps(group, where, "auto_pure_linear").evaluate({FILL: 24.0})
    assert (again[0], len(runs), list(group.renders), list(group.strategies)) == (first[0], 1, [], ["auto_pure_linear"])
    other = search.SearchSteps(group, where, "auto_pure_linear").evaluate({FILL: 30.0})
    assert (other[0].parent == first[0].parent, len(runs)) == (False, 2)


def test_a_failed_step_reads_as_none(tmp_path, monkeypatch, capsys):
    group, source = _group(tmp_path)

    def broken(*_a):
        raise RuntimeError("child died")

    monkeypatch.setattr(presets, "run_child", broken)
    steps = search.SearchSteps(group, (source, source.parent, 100), "auto_pure_linear")
    assert steps.evaluate({FILL: 24.0}) is None
    assert steps.evaluate({FILL: 24.0}) is None
    assert capsys.readouterr().out.count("child died") == 1


def test_a_cathar_step_is_seeded_with_the_group_cli_steps_only(tmp_path, monkeypatch):
    group, source = _group(tmp_path, "cathar")
    own = source.parent / "cathar"
    own.mkdir()
    sf.write(str(own / "declick.wav"), [0.0] * 10, 100)
    (own / "declick.json").write_text(json.dumps({"command": ["x"], "input_sha256": "y"}), encoding="utf-8")
    sf.write(str(own / "polished.wav"), [0.0] * 10, 100)
    (own / "render_marker.json").write_text(json.dumps({"digest": "g", "clean": True}), encoding="utf-8")
    seen = {}

    def child(source_path, preset_dir, _engine, _strategy, overlay_path, stage_cache):
        seen.update(files=sorted(p.name for p in (Path(preset_dir) / "cathar").iterdir()), cache=stage_cache)
        seen["alpha"] = yaml.safe_load(Path(overlay_path).read_text(encoding="utf-8"))["cathar_alpha"]
        return source_path

    monkeypatch.setattr(presets, "run_child", child)
    monkeypatch.setattr(judge, "judge", lambda _s, _r: _verdict(1.0))
    steps = search.SearchSteps(group, (source, source.parent, 100), "cathar")
    assert steps.evaluate({"cathar_alpha": 1.25}) is not None
    assert seen["files"] == ["declick.json", "declick.wav", "seed_marker.json"]
    assert seen["alpha"] == 1.25
    assert seen["cache"] == tmp_path / "stage_cache"


def test_the_search_charges_a_child_per_file_in_a_batch(monkeypatch):
    from modules import batch_jobs

    monkeypatch.setattr(config, "TWO_PASS_ENABLE", True)
    monkeypatch.setattr(config, "TWO_PASS_CANDIDATES", [])
    monkeypatch.setattr(config, "TWO_PASS_SEARCH", True)
    assert batch_jobs.processes_per_file() == 2
