"""The control table's learner stub: it reads stored group verdicts and proposes bounded offsets, writing nothing."""

import json

from scripts import learn_control_table as learn

PRESETS = {"apl_v10": {"engine": "auto_pure_linear", "overrides": {"pause_floor_fill_db": 24.0, "apl_suppress_noise_bias": 2.0}}}
SHIPPED = {"pause_floor_fill_db": 18.0, "apl_suppress_noise_bias": 1.0}


def _group(route, winner, prog=None, pause=None):
    readings = {}
    if prog is not None:
        readings["hiss_prog_excess_db.source.median"] = prog
    if pause is not None:
        readings["hiss_pause_excess_db.source.median"] = pause
    return {"route": route, "winner": winner, "incumbent": {"readings": readings}}


def _results(tmp_path, groups, name="tape"):
    folder = tmp_path / name
    folder.mkdir(parents=True)
    (folder / learn.RESULT_NAME).write_text(json.dumps({"groups": groups}), encoding="utf-8")
    return folder / learn.RESULT_NAME


def test_a_cell_with_enough_wins_proposes_their_median_offset(tmp_path):
    _results(tmp_path, [_group("speech", "apl_v10", prog=20.0)] * 3 + [_group("speech", "incumbent", prog=25.0)])
    _results(tmp_path, [_group("music", "apl_v10", pause=3.0), _group("music", "incumbent"), "not a group"], name="other")
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / learn.RESULT_NAME).write_text("{", encoding="utf-8")
    cells = learn.collect(learn.find_results([tmp_path, tmp_path / "missing"]), PRESETS, SHIPPED)
    assert cells[("speech", "loud")]["groups"] == 4 and len(cells[("speech", "loud")]["wins"]) == 3
    proposal = learn.propose(cells, min_wins=3)
    assert proposal[("speech", "loud")] == {"noise_bias": 1.0, "gain_floor_db": 0.0, "fill_db": 6.0}
    # One win is under the minimum: the shipped constant stays.
    assert proposal[("music", "faint")] == {"noise_bias": 0.0, "gain_floor_db": 0.0, "fill_db": 0.0}


def test_the_audibility_proxy_bins_the_ear_s_source_excess():
    assert learn.audibility_class(None) is None
    assert [learn.audibility_class(value) for value in (-1.0, 3.0, 10.0, 30.0)] == ["inaudible", "faint", "audible", "loud"]
    assert learn.offsets({"pause_floor_fill_db": 30.0, "linear_air_gain_db": 0.0, "cathar_alpha": 1.5}, SHIPPED) == {"fill_db": 12.0}


def test_the_dry_run_prints_and_saves_its_report_and_nothing_else(tmp_path, capsys, monkeypatch):
    _results(tmp_path, [_group("speech", "apl_v10", prog=20.0)])
    monkeypatch.setattr(learn.cfg, "TWO_PASS_PRESETS", PRESETS)
    monkeypatch.setattr(learn.cfg, "CONFIG", SHIPPED)
    report = tmp_path / "report.json"
    assert learn.main(["--root", str(tmp_path), "--min-wins", "1", "--json", str(report)]) == 0
    printed = capsys.readouterr().out
    assert "Dry run: nothing is written." in printed and "speech" in printed
    rows = json.loads(report.read_text(encoding="utf-8"))["cells"]
    assert rows == [
        {"route": "speech", "audibility": "loud", "groups": 1, "wins": 1, "noise_bias": 1.0, "gain_floor_db": 0.0, "fill_db": 6.0}
    ]
    assert learn.main(["--root", str(tmp_path / "missing")]) == 0
