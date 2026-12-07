"""`--only NAME[,NAME...]` restricts every set and resumes into the run's own folders (review finding 16)."""

import json

from scripts import confirm_presets_holdout as holdout
from scripts import confirm_presets_tally as tally
from scripts import confirm_two_pass_presets as driver


def test_only_parses_a_comma_list():
    assert tally.only_names(None) is None
    assert tally.only_names(" , ") is None
    assert tally.only_names("a, b,c") == ("a", "b", "c")
    assert driver.parse_args(["--only", "000_a,clipx"]).only == ("000_a", "clipx")


def test_local_and_holdout_names_follow_the_list(tmp_path):
    names = ["000_a", "017_b", "005_c", "900_d"]
    assert tally.local_names(names, ("017_b", "005_c")) == ["017_b", "005_c"]
    assert tally.local_names(names, "000_a") == ["000_a"]
    assert tally.local_names(names, ("900_d",)) == []
    (tmp_path / "inputs.json").write_text(json.dumps(names), encoding="utf-8")
    assert holdout.holdout_names(tmp_path, ("900_d", "000_a")) == ["000_a", "900_d"]


def test_rows_match_an_excerpt_stem_or_a_fixture_name():
    ia, fixture = {"excerpt": "clip_one.wav"}, {"excerpt": "mid03musiconlym15hum.wav"}
    assert tally.row_wanted(None, ia)
    assert tally.row_wanted(("clip_one",), ia)
    assert tally.row_wanted(("mid03_musiconly_m15_hum",), fixture)
    assert not tally.row_wanted(("clip_two", "mid03_musiconly_m15_hum"), ia)


def test_the_manifest_is_narrowed_before_max_clips(tmp_path, monkeypatch):
    rows = [{"excerpt": f"clip{index}.wav"} for index in range(5)]
    (tmp_path / "manifest.json").write_text(json.dumps({"excerpts": rows}), encoding="utf-8")
    monkeypatch.setattr(driver, "source_dir", lambda _ctx, _kind: tmp_path)
    picked = driver.source_manifest(None, "ia", 1, ("clip3", "clip4"))
    assert picked["excerpts"] == [{"excerpt": "clip3.wav"}]
    assert len(driver.source_manifest(None, "ia")["excerpts"]) == 5


def test_only_resumes_into_the_full_runs_folder(tmp_path):
    assert driver.out_folder(tmp_path, ["p"], False) == ("p", tmp_path / "p")
    assert driver.out_folder(tmp_path, ["p"], True)[1] == tmp_path / "p_dry"
