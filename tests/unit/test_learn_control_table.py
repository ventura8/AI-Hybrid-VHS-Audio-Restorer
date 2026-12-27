"""The control table's learner: it reads stored group verdicts and proposes guard-safe bounded offsets, writing nothing."""

import json

from scripts import learn_control_table as learn

PRESETS = {
    "apl_v10": {"engine": "auto_pure_linear", "overrides": {"pause_floor_fill_db": 24.0, "linear_air_gain_db": 0.0}},
    "apl_fill24": {"engine": "auto_pure_linear", "overrides": {"pause_floor_fill_db": 24.0}},
    "apl_fill30": {"engine": "auto_pure_linear", "overrides": {"pause_floor_fill_db": 30.0}},
    "cathar_final": {"engine": "cathar", "overrides": {"cathar_alpha": 1.5}},
}
SHIPPED = {"pause_floor_fill_db": 18.0, "apl_suppress_noise_bias": 1.0}


def _cand(margin=1.0, moved=(), trips=()):
    return {"margin": margin, "moved_worse": list(moved), "trips": list(trips)}


def _group(route, winner="incumbent", prog=None, pause=None, candidates=None):
    readings = {}
    if prog is not None:
        readings["hiss_prog_excess_db.source.median"] = prog
    if pause is not None:
        readings["hiss_pause_excess_db.source.median"] = pause
    incumbent = {"readings": readings, "trips": []}
    return {"route": route, "winner": winner, "incumbent": incumbent, "candidates": candidates or {}}


def _results(tmp_path, groups, name="tape"):
    folder = tmp_path / name
    folder.mkdir(parents=True)
    (folder / learn.RESULT_NAME).write_text(json.dumps({"groups": groups}), encoding="utf-8")
    return folder / learn.RESULT_NAME


def test_the_strongest_clean_better_level_is_proposed_and_a_guard_refuses_the_next(tmp_path):
    """A clean better level is taken; the guard that blocked the next one bounds it."""
    safe = {"apl_fill24": _cand(), "apl_fill30": _cand(moved=["hiss_prog_kept_soft_db.output.median"]), "cathar_final": _cand()}
    _results(tmp_path, [_group("speech", "apl_fill24", prog=20.0, candidates=safe)] * 3)
    _results(tmp_path, ["not a group"], name="other")
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / learn.RESULT_NAME).write_text("{", encoding="utf-8")
    cells = learn.collect(learn.find_results([tmp_path, tmp_path / "missing"]), PRESETS, SHIPPED)
    assert (cells[("speech", "loud")]["groups"], len(cells[("speech", "loud")]["wins"])) == (3, 3)
    picked = learn.choices(cells, min_wins=3)
    assert picked[("speech", "loud")]["fill_db"] == {"offset": 6.0, "evidence": 3, "bound": "hiss_prog_kept_soft_db"}
    proposal = learn.propose(cells, min_wins=3)
    assert proposal[("speech", "loud")] == {"noise_bias": 0.0, "gain_floor_db": 0.0, "fill_db": 6.0}


def test_a_level_with_too_little_pure_evidence_stays_at_zero(tmp_path):
    """One clean group is under the minimum, and a knob no pure preset moved has no evidence."""
    _results(tmp_path, [_group("music", pause=3.0, candidates={"apl_fill24": _cand()})])
    picked = learn.choices(learn.collect(learn.find_results([tmp_path]), PRESETS, SHIPPED), min_wins=3)
    assert picked[("music", "faint")]["fill_db"]["bound"].startswith("1 pure group(s) at +6")
    assert picked[("music", "faint")]["noise_bias"]["bound"] == "no evidence"


def test_a_non_pure_candidate_blocked_on_soft_programme_holds_the_cell_back(tmp_path):
    """A combined preset blocked at the same offset refuses it: the cell holds at 0."""
    soft = {"apl_fill24": _cand(), "apl_v10": _cand(moved=["hiss_prog_kept_soft_db.output.median"])}
    _results(tmp_path, [_group("speech", prog=20.0, candidates=soft)] * 3)
    cells = learn.collect(learn.find_results([tmp_path]), PRESETS, SHIPPED)
    choice = learn.choices(cells, min_wins=3)[("speech", "loud")]["fill_db"]
    assert choice == {"offset": 0.0, "evidence": 0, "bound": "hiss_prog_kept_soft_db"}


def test_blocking_guards_ignore_trips_the_incumbent_already_had():
    """Only the campaign's guards count, and not a trip the incumbent already had."""
    incumbent = {"trips": ["hiss_pump_db.output.median"]}
    candidate = _cand(moved=["gap_mod_dist_db.output.median"], trips=["hiss_pump_db.output.median", "balance_top_db.output.median"])
    assert learn.blocking_guards(candidate, incumbent) == ["balance_top_db"]
    assert learn.evidence(_cand(), {}, PRESETS["cathar_final"], SHIPPED) is None


def test_the_audibility_proxy_bins_the_ear_s_source_excess():
    """The ear's source excess bins into the four classes; non-table keys move no knob."""
    assert learn.audibility_class(None) is None
    assert [learn.audibility_class(value) for value in (-1.0, 3.0, 10.0, 30.0)] == ["inaudible", "faint", "audible", "loud"]
    assert learn.offsets({"pause_floor_fill_db": 30.0, "linear_air_gain_db": 0.0, "cathar_alpha": 1.5}, SHIPPED) == {"fill_db": 12.0}


def test_the_dry_run_prints_and_saves_its_report_and_nothing_else(tmp_path, capsys, monkeypatch):
    """The dry run prints the table line and saves the report with each knob's reason."""
    _results(tmp_path, [_group("speech", "apl_fill24", prog=20.0, candidates={"apl_fill24": _cand()})])
    _results(tmp_path, [_group("speech")], name="no_reading")
    monkeypatch.setattr(learn.cfg, "TWO_PASS_PRESETS", PRESETS)
    monkeypatch.setattr(learn.cfg, "CONFIG", SHIPPED)
    report = tmp_path / "report.json"
    assert learn.main(["--root", str(tmp_path), "--min-wins", "1", "--json", str(report)]) == 0
    printed = capsys.readouterr().out
    assert "Dry run: nothing is written." in printed
    assert "two_pass_control_table: 'speech.loud fill_db=6'" in printed
    rows = json.loads(report.read_text(encoding="utf-8"))["cells"]
    assert (
        rows[0]["fill_db"],
        rows[0]["wins"],
        rows[0]["why"]["fill_db"]["evidence"],
        learn.main(["--root", str(tmp_path / "missing")]),
    ) == (6.0, 1, 1, 0)
