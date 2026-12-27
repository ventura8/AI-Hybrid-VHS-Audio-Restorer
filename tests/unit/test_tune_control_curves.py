"""The control-curve table's search (`scripts/tune_control_curves.py`) and its one-line form (`control_curves`)."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from modules import control_curves
from scripts import private_names
from scripts import tune_control_curves as tcc

CELL = ("speech", "audible")


def test_the_table_line_round_trips_and_the_shipped_table_is_empty():
    table = control_curves.default_table()
    assert control_curves.encode_table(table) == ""
    assert control_curves.parse_table("") == table
    table[CELL]["noise_bias"] = 0.5
    table[("music", "loud")]["fill_db"] = -3.0
    line = control_curves.encode_table(table)
    assert line == "speech.audible noise_bias=0.5; music.loud fill_db=-3"
    assert control_curves.parse_table(line) == control_curves.bounded(table)


def test_the_table_line_is_bounded_and_refuses_what_it_cannot_read():
    assert control_curves.parse_table("speech.loud noise_bias=99")[("speech", "loud")]["noise_bias"] == 3.0
    for bad in ("speech.nowhere fill_db=1", "talk.loud fill_db=1", "speech.loud hum=1", "speech.loud fill_db=x"):
        with pytest.raises(ValueError):
            control_curves.parse_table(bad)


def test_the_shipped_configuration_reads_the_shipped_table():
    assert control_curves.TABLE == control_curves.default_table()


def test_with_table_pins_the_key_at_zero_and_table_of_reads_it_back():
    table = control_curves.default_table()
    assert tcc.with_table({"a": 1, tcc.TABLE_KEY: "speech.loud fill_db=3"}, table) == {"a": 1, tcc.TABLE_KEY: ""}
    table[CELL]["fill_db"] = 3.0
    settings = tcc.with_table({"a": 1}, table)
    assert settings[tcc.TABLE_KEY] == "speech.audible fill_db=3"
    assert tcc.table_of(settings) == table


def test_a_step_stays_inside_its_bound():
    table = control_curves.default_table()
    table[CELL]["noise_bias"] = 3.0
    assert tcc.stepped(table, CELL, "noise_bias", 1) is None
    down = tcc.stepped(table, CELL, "noise_bias", -1)
    assert down[CELL]["noise_bias"] == 2.75
    assert table[CELL]["noise_bias"] == 3.0
    table[CELL]["fill_db"] = 11.0
    assert tcc.stepped(table, CELL, "fill_db", 1)[CELL]["fill_db"] == 12.0


def test_a_cell_offers_each_knob_up_and_down():
    moves = tcc.cell_moves(tcc.SWITCHES, CELL)
    assert len(moves) == 6
    lines = sorted(settings[tcc.TABLE_KEY] for settings in moves.values())
    assert "speech.audible noise_bias=0.25" in lines
    assert "speech.audible gain_floor_db=-3" in lines
    assert all(settings["two_pass_control_curves"] for settings in moves.values())


def test_the_cursor_stays_on_a_cell_that_moved_and_plateaus_after_a_quiet_pass():
    state = tcc.fresh_state({})
    tcc.advance(state, True)
    assert (tcc.current_cell(state), state["quiet"]) == (tcc.CELLS[0], 0)
    state["quiet"] = len(tcc.CELLS) - 2
    tcc.advance(state, False)
    assert not tcc.plateaued(state)
    tcc.advance(state, False)
    assert tcc.plateaued(state)
    assert tcc.current_cell(state) == tcc.CELLS[2]


def test_the_held_out_slice_must_not_share_a_slug_or_a_file(tmp_path):
    clip = tmp_path / "a.mp4"
    assert not tcc.overlap({"t": str(tmp_path / "t.mp4")}, {"c": str(clip)})
    assert tcc.overlap({"t": str(clip)}, {"c": str(clip)}) == ["c"]
    assert tcc.overlap({"c": "x"}, {"c": "y"}) == ["c"]


def test_the_config_line_is_replaced_or_appended():
    text = 'a: 1\ntwo_pass_control_table: ""\nb: 2\n'
    assert tcc.set_config_line(text, "speech.loud fill_db=3") == 'a: 1\ntwo_pass_control_table: "speech.loud fill_db=3"\nb: 2\n'
    assert tcc.set_config_line("a: 1\n", "") == 'a: 1\ntwo_pass_control_table: ""\n'


def test_write_table_saves_the_line_and_sets_the_config(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text('two_pass_control_table: ""\n', encoding="utf-8")
    settings = {tcc.TABLE_KEY: "music.faint gain_floor_db=2"}
    assert tcc.write_table(tmp_path, settings, config) == "music.faint gain_floor_db=2"
    saved = json.loads((tmp_path / tcc.TABLE_JSON).read_text(encoding="utf-8"))
    assert saved["cells"] == [{"route": "music", "audibility": "faint", "noise_bias": 0.0, "gain_floor_db": 2.0, "fill_db": 0.0}]
    assert "music.faint gain_floor_db=2" in config.read_text(encoding="utf-8")


def _fake_loop(monkeypatch, accepted):
    calls = {}

    def settle(state, number, _incumbent, everything, verdicts, accept):
        calls["settle"] = (number, sorted(everything), accept)
        state["rounds"].append({"round": number, "verdicts": verdicts, "accepted": accepted})
        return accepted

    monkeypatch.setattr(tcc.loop, "run_and_judge", lambda *a: {"v": 1})
    monkeypatch.setattr(tcc.loop, "corpus_check", lambda *a: None)
    monkeypatch.setattr(tcc.loop, "settle", settle)
    monkeypatch.setattr(tcc.loop, "report_round", lambda *a, **k: calls.setdefault("report", True))
    monkeypatch.setattr(tcc.loop, "save_state", lambda out_dir, state: calls.setdefault("saved", dict(state)))
    return calls


def test_a_round_judges_the_cell_and_moves_the_cursor(monkeypatch, tmp_path):
    calls = _fake_loop(monkeypatch, None)
    args = SimpleNamespace(engine="apl", ranking={}, floors=None, corpus_guard=None)
    state = tcc.fresh_state(dict(tcc.SWITCHES))
    assert tcc.run_cell_round(args, {"t": "t.mp4"}, tmp_path, state, 1) is False
    assert len(calls["settle"][1]) == 7
    assert calls["report"]
    assert state["rounds"][-1]["cell"] == list(tcc.CELLS[0])
    assert state["cell"] == 1
    assert state["number"] == 1


def test_a_round_on_a_cell_at_its_bounds_judges_nothing(monkeypatch, tmp_path):
    calls = _fake_loop(monkeypatch, "x")
    monkeypatch.setattr(tcc, "cell_moves", lambda *a: {})
    state = tcc.fresh_state({})
    assert tcc.run_cell_round(SimpleNamespace(), {}, tmp_path, state, 4) is False
    assert "settle" not in calls
    assert state["quiet"] == 1


def _sets(tmp_path, tapes, clips):
    for name, rows in (("tapes.json", tapes), ("corpus.json", clips)):
        (tmp_path / name).write_text(json.dumps(rows), encoding="utf-8")
    return tmp_path / "tapes.json", tmp_path / "corpus.json"


def test_the_sets_are_read_and_checked(tmp_path):
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"")
    tapes, corpus = _sets(tmp_path, {"t": "t.mp4"}, {"c": str(clip)})
    assert tcc._read_sets(SimpleNamespace(tapes=tapes, corpus=corpus)) == {"t": "t.mp4"}
    tapes, corpus = _sets(tmp_path, {"c": "t.mp4"}, {"c": str(clip)})
    with pytest.raises(SystemExit, match="share c"):
        tcc._read_sets(SimpleNamespace(tapes=tapes, corpus=corpus))
    with pytest.raises(SystemExit, match="not found"):
        tcc._read_sets(SimpleNamespace(tapes=tmp_path / "none.json", corpus=corpus))


def _stub_judging(monkeypatch):
    monkeypatch.setattr(tcc.loop, "loop_floors", lambda args: None)
    monkeypatch.setattr(tcc.loop.guards_mod, "loop_guards", lambda *a: None)
    monkeypatch.setattr(tcc.loop.judging, "veto_floors", lambda floors: None)
    monkeypatch.setattr(tcc.loop.scoring, "resolve_families", lambda families, grid, gates: families)


def test_main_resumes_runs_to_the_plateau_and_writes_the_table(monkeypatch, tmp_path):
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"")
    tapes, corpus = _sets(tmp_path, {"t": "t.mp4"}, {"c": str(clip)})
    out = tmp_path / "out"
    saved = {"incumbent": {tcc.TABLE_KEY: "speech.loud fill_db=3"}, "rounds": [], "candidates": {}, "cell": 0, "quiet": 15}
    (out / "apl").mkdir(parents=True)
    monkeypatch.setattr(tcc.loop.tune, "load_grid", lambda path: {"ranking": {}})
    _stub_judging(monkeypatch)
    monkeypatch.setattr(tcc.loop, "enable_stage_cache", lambda *a: None)
    monkeypatch.setattr(tcc.loop.corpus, "guard_from_args", lambda *a: None)
    monkeypatch.setattr(tcc, "check_listener", lambda: None)
    monkeypatch.setattr(tcc, "run_seed_round", lambda args, t, o, state: state.update(seeded=True))
    rounds = []
    monkeypatch.setattr(tcc, "run_cell_round", lambda args, t, o, state, number: rounds.append(number) or tcc.advance(state, False))
    argv = ["--tapes", str(tapes), "--corpus", str(corpus), "--out", str(out), "--stage-cache", str(tmp_path / "cache")]
    initial = tcc._prepare(tcc._parse_args(argv), out / "apl")
    tcc.loop.save_state(out / "apl", {**initial, **saved})
    assert tcc.main(argv) == 0
    assert rounds == [1]
    saved = json.loads((out / "apl" / tcc.TABLE_JSON).read_text(encoding="utf-8"))
    assert saved[tcc.TABLE_KEY] == "speech.loud fill_db=3"


def test_a_state_from_another_loop_starts_fresh(monkeypatch, tmp_path):
    monkeypatch.setattr(tcc.loop.tune, "load_grid", lambda path: {"ranking": {"r": 1}})
    _stub_judging(monkeypatch)
    monkeypatch.setattr(tcc.loop.corpus, "guard_from_args", lambda *a: "guard")
    (tmp_path / "state.json").write_text(json.dumps({"incumbent": {}, "rounds": [], "candidates": {}}), encoding="utf-8")
    tapes, corpus = _sets(tmp_path, {"t": "t.mp4"}, {"c": "c.mp4"})
    args = tcc._parse_args(["--tapes", str(tapes), "--corpus", str(corpus), "--start", '{"k": 1}'])
    state = tcc._prepare(args, tmp_path)
    assert state["cell"] == 0
    assert state["incumbent"] == {"k": 1, **tcc.SWITCHES}
    assert args.ranking == {"r": 1}
    assert args.corpus_guard == "guard"


def test_the_time_budget_sets_a_deadline_only_when_asked():
    assert (tcc.budget_deadline(5.0, None), tcc.budget_deadline(5.0, 2.0)) == (float("inf"), 7205.0)


def test_the_run_says_why_it_stopped():
    state = tcc.fresh_state({})
    assert tcc.stop_reason(state, 9, 8) == "round cap"
    assert tcc.stop_reason(state, 3, 8).startswith("time budget")
    state["quiet"] = len(tcc.CELLS)
    assert tcc.stop_reason(state, 3, 8) == "plateau"


def _default_input(path):
    if not path.exists():
        pytest.skip(f"{path} is a local input, not in this checkout")
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_default_inputs_share_no_slug():
    tapes = _default_input(tcc.DEFAULT_TAPES)
    clips = _default_input(tcc.DEFAULT_CORPUS)
    assert (len(tapes), len(clips), sorted(set(tapes) & set(clips))) == (4, 30, [])


# The sets the held-out slice must stay out of: v151's confirmation holdout (never tuned on), the v10 loops'
# corpus guards and the IA hunt the confirmations read.
HOLDOUT = Path(r"D:\ai_restore_work\v151_holdout\inputs.json")
GUARDS = (Path(r"E:\ai_restore_work\corpus_apl.json"), Path(r"E:\ai_restore_work\corpus_cathar.json"))
HUNT = (Path(r"D:\ai_restore_work\v151_confirm\scenes_ia.json"),)


def _slugs(paths):
    if not all(path.exists() for path in paths):
        pytest.skip("the excluded sets' manifests are not on this machine")
    return set().union(*(json.loads(path.read_text(encoding="utf-8")) for path in paths))


def test_the_held_out_slice_stays_out_of_the_holdout_the_guards_and_the_hunt():
    clips = set(_default_input(tcc.DEFAULT_CORPUS))
    excluded = _slugs((HOLDOUT, *GUARDS, *HUNT))
    assert sorted(clips & excluded) == []


def _drive_is_mounted(path):
    """Whether the path names a drive that is there: a Windows path read on Linux has an empty anchor, and Path("") exists."""
    return bool(path.anchor) and Path(path.anchor).exists()


def _media_paths():
    if not private_names.available():
        pytest.skip("the private list that finds the tapes behind their ids is not on this machine")
    rows = {**_default_input(tcc.DEFAULT_TAPES), **_default_input(tcc.DEFAULT_CORPUS)}
    paths = [Path(tcc.local_path(path)) for path in rows.values()]
    if not all(_drive_is_mounted(path) for path in paths):
        pytest.skip("the media drives are not mounted here")
    return paths


def test_the_default_inputs_point_to_existing_distinct_media():
    paths = _media_paths()
    missing = [str(path) for path in paths if not path.is_file()]
    assert (missing, len({str(path).lower() for path in paths})) == ([], 34)
