"""The control-curve tuner's round 0 (the proposed table against v1.5.1), its narrowing and its listener check."""

import json
from types import SimpleNamespace

import pytest

from scripts import tune_control_curves as tcc
from tests.unit.test_tune_control_curves import _fake_loop

CELL = ("speech", "audible")


def test_the_baseline_is_the_zero_table_and_the_seed_judges_the_proposed_once():
    proposed = {**tcc.SWITCHES, tcc.TABLE_KEY: "speech.audible fill_db=3"}
    assert tcc.baseline_of(proposed) == tcc.SWITCHES
    state = tcc.fresh_state(proposed)
    baseline, moves = tcc.seed_moves(state)
    assert baseline == tcc.SWITCHES
    assert list(moves.values()) == [proposed]
    state["seeded"] = True
    assert tcc.seed_moves(state) is None
    assert tcc.seed_moves(tcc.fresh_state(dict(tcc.SWITCHES))) is None


def test_the_proposed_table_is_read_from_a_line_or_a_json_file(tmp_path):
    assert tcc.read_table("") == ""
    assert tcc.read_table("speech.loud fill_db=99") == "speech.loud fill_db=12"
    path = tmp_path / "control_table.json"
    path.write_text(json.dumps({tcc.TABLE_KEY: "music.faint noise_bias=0.5"}), encoding="utf-8")
    assert tcc.read_table(str(path)) == "music.faint noise_bias=0.5"
    args = SimpleNamespace(start='{"a": 1}', table=str(path))
    assert tcc.start_settings(args) == {"a": 1, **tcc.SWITCHES, tcc.TABLE_KEY: "music.faint noise_bias=0.5"}


def test_the_search_can_be_narrowed():
    """`--cells`, `--knobs` and `--directions` name a subset; a name the table lacks is refused."""
    assert tcc.parse_cells("") == []
    assert tcc.parse_cells("speech.audible") == [CELL]
    assert tcc.parse_moves("fill_db", "up") == [("fill_db", 1)]
    assert len(tcc.parse_moves("", "both")) == 6
    with pytest.raises(ValueError):
        tcc.parse_cells("talk.loud")
    with pytest.raises(ValueError):
        tcc.parse_moves("hum", "up")


def test_a_narrowed_search_keeps_its_narrowing_in_the_state():
    """The narrowing survives a JSON round trip of the state, so a resume searches the same cells and moves."""
    state = tcc.new_state(SimpleNamespace(cells="speech.audible", knobs="fill_db", directions="down"), {})
    state = json.loads(json.dumps(state))
    assert tcc.search_cells(state) == [CELL]
    assert tcc.search_moves(state) == [("fill_db", -1)]
    tcc.advance(state, False)
    assert tcc.plateaued(state)
    assert tcc.current_cell(state) == CELL
    assert len(tcc.cell_moves(tcc.SWITCHES, CELL, tcc.search_moves(state))) == 1
    assert len(tcc.cell_moves(tcc.SWITCHES, CELL, [("fill_db", 1)])) == 1


def _seed_loop(monkeypatch, accepted):
    calls = _fake_loop(monkeypatch, accepted)
    saved = []
    monkeypatch.setattr(tcc.loop, "save_state", lambda out_dir, state: saved.append(state.get("seeded")))
    return calls, saved


def test_a_seed_that_fails_starts_from_the_baseline(monkeypatch, tmp_path):
    """A proposed table the gate refuses leaves the v1.5.1 table as the incumbent, and the seed is never repeated."""
    calls, saved = _seed_loop(monkeypatch, None)
    args = SimpleNamespace(engine="apl", ranking={}, floors=None, corpus_guard=None)
    state = tcc.fresh_state({**tcc.SWITCHES, tcc.TABLE_KEY: "speech.audible fill_db=3"})
    tcc.run_seed_round(args, {"t": "t.mp4"}, tmp_path, state)
    assert state["incumbent"] == tcc.SWITCHES
    assert state["rounds"][-1]["cell"] == "seed"
    assert saved == [True]
    assert calls["settle"][0] == 0
    assert len(calls["settle"][1]) == 2
    tcc.run_seed_round(args, {"t": "t.mp4"}, tmp_path, state)
    assert len(state["rounds"]) == 1


def test_a_seed_that_passes_keeps_the_proposed_table(monkeypatch, tmp_path):
    """A proposed table the gate accepts is the incumbent the cells start from."""
    _seed_loop(monkeypatch, "x")
    proposed = {**tcc.SWITCHES, tcc.TABLE_KEY: "speech.audible fill_db=3"}
    state = tcc.fresh_state(proposed)
    tcc.run_seed_round(SimpleNamespace(engine="apl", ranking={}, floors=None, corpus_guard=None), {}, tmp_path, state)
    assert state["incumbent"] == proposed
    assert state["seeded"]


def test_the_run_needs_the_calibrated_listener(monkeypatch):
    """Without a listener calibration the run stops before rendering anything."""
    auditory = tcc.import_module("modules.ear.auditory")
    monkeypatch.setattr(auditory, "PLAYBACK_CALIBRATION", None)
    with pytest.raises(SystemExit, match="AI_RESTORE_LISTENER"):
        tcc.check_listener()
    monkeypatch.setattr(auditory, "PLAYBACK_CALIBRATION", {"id": "cal"})
    tcc.check_listener()
