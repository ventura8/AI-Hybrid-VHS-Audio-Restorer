"""The control-curve tuner's `--audibility` binning and its `--cells auto` order from the cell census."""

import json
from types import SimpleNamespace

import pytest

from scripts import tune_control_curves as tcc

CENSUS = {"total": {"relative": {"speech.inaudible": 9, "music.faint": 30, "silence.loud": 0}, "ear": {"speech.loud": 5}}}


def test_the_ear_binning_enters_every_render_and_relative_leaves_the_key_out():
    assert tcc.binning_switch("relative") == {}
    assert tcc.binning_switch("ear") == {tcc.AUDIBILITY_KEY: "ear"}
    args = SimpleNamespace(start="{}", table="", audibility="ear")
    assert tcc.start_settings(args) == {**tcc.SWITCHES, tcc.AUDIBILITY_KEY: "ear"}
    assert tcc.start_settings(SimpleNamespace(start="{}", table="")) == tcc.SWITCHES


def test_auto_orders_the_cells_by_census_frames_under_the_binning():
    assert tcc.parse_cells("auto", CENSUS, "relative") == [("music", "faint"), ("speech", "inaudible")]
    assert tcc.parse_cells("auto", CENSUS, "ear") == [("speech", "loud")]
    with pytest.raises(ValueError):
        tcc.parse_cells("auto")
    with pytest.raises(ValueError):
        tcc.census_cells({"total": {}}, "ear")


def test_a_new_state_reads_the_census_only_for_auto(tmp_path):
    path = tmp_path / "cell_census.json"
    path.write_text(json.dumps(CENSUS), encoding="utf-8")
    args = SimpleNamespace(cells="auto", knobs="", directions="both", census=path, audibility="relative")
    state = json.loads(json.dumps(tcc.new_state(args, {})))
    assert tcc.search_cells(state) == [("music", "faint"), ("speech", "inaudible")]
    assert tcc.read_census(SimpleNamespace(cells="", census=path)) is None
    assert tcc.read_census(SimpleNamespace(cells="auto", census=tmp_path / "missing.json")) is None


def test_the_options_parse(tmp_path):
    args = tcc._parse_args(["--cells", "auto", "--audibility", "ear", "--census", str(tmp_path / "c.json")])
    assert args.cells == "auto"
    assert args.audibility == "ear"
    assert args.census == (tmp_path / "c.json").resolve()
