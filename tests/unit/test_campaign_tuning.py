"""Regression checks for control-curve campaign evidence, with no external renders."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from modules.ear import auditory, pair_alignment
from scripts import autotune_corpus as corpus
from scripts import learn_control_table as learn
from scripts import tune_config_checks as checks
from scripts import tune_control_curves as tuner
from tests.unit.test_autotune_corpus import _fake_scoring, _guard, _variant, _verdicts, _write_report
from tests.unit.test_tune_control_curves import _fake_loop, _sets, _stub_judging


def test_empty_corpus_stops_before_a_search(tmp_path):
    path = tmp_path / "clips.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="corpus"):
        corpus.load_clips(path)


def test_empty_tuning_manifest_stops_before_a_search(tmp_path, monkeypatch):
    argv = _campaign(tmp_path, monkeypatch)
    (tmp_path / "tapes.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="--tapes"):
        tuner.main(argv)
    tuner.loop.run_and_judge.assert_not_called()


@pytest.mark.parametrize("cached", [False, True])
def test_no_usable_baseline_cannot_hold_a_candidate(tmp_path, monkeypatch, cached):
    guard = corpus.Guard({"a": "a.mp4"}, ("base", {}), 2, {}, tmp_path)
    render = Mock(side_effect=corpus.renders.RenderFailed("base", {"a": "failed"}))
    monkeypatch.setattr(corpus, "score", Mock())
    if cached:
        path = tmp_path / "cands" / "move" / corpus.TRIPS_JSON
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"left_out": ["a"], "trips": {}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="corpus"):
        corpus.accepts(guard, "apl", ("move", {}), render, {})


def test_hard_link_is_the_same_tape(tmp_path):
    tape = tmp_path / "tape"
    tape.write_bytes(b"one")
    other = tmp_path / "clip"
    other.hardlink_to(tape)
    assert tuner.overlap({"training": tape}, {"held": other}) == ["held"]


def _campaign(tmp_path, monkeypatch):
    tape, clip = tmp_path / "tape", tmp_path / "clip"
    tape.touch()
    clip.touch()
    tapes, corpus_path = _sets(tmp_path, {"t": str(tape)}, {"c": str(clip)})
    _stub_judging(monkeypatch)
    monkeypatch.setattr(tuner, "check_listener", Mock())
    monkeypatch.setattr(tuner.loop, "enable_stage_cache", Mock())
    monkeypatch.setattr(tuner.loop.corpus, "guard_from_args", Mock(return_value=None))
    monkeypatch.setattr(tuner.loop.tune, "load_grid", lambda path: {"ranking": {}})
    monkeypatch.setattr(tuner.loop, "run_and_judge", Mock(return_value={}))
    monkeypatch.setattr(tuner.loop, "report_round", Mock())
    return ["--out", str(tmp_path), "--tapes", str(tapes), "--corpus", str(corpus_path), "--cells", "speech.loud"]


def test_replacing_a_tape_in_place_invalidates_the_campaign(tmp_path, monkeypatch):
    argv = _campaign(tmp_path, monkeypatch)
    assert tuner.main(argv) == 0
    (tmp_path / "tape").write_bytes(b"replacement")
    with pytest.raises(SystemExit, match="campaign"):
        tuner.main(argv)


def _winning_campaign(tmp_path, monkeypatch):
    argv = _campaign(tmp_path, monkeypatch) + ["--table", "speech.loud fill_db=3", "--corpus-max-trips", "0"]
    start = tuner.start_settings(tuner._parse_args(argv))
    cid = tuner.loop.candidate_id(start)
    baseline = tuner.baseline_of(start)
    guard = _guard(tmp_path, max_trips=0)._replace(
        clips={"c": str(tmp_path / "clip")}, baseline=(tuner.loop.candidate_id(baseline), baseline)
    )
    monkeypatch.setattr(corpus, "guard_from_args", Mock(return_value=guard))
    monkeypatch.setattr(tuner.loop, "run_candidate", Mock())
    monkeypatch.setattr(tuner.loop, "run_and_judge", Mock(side_effect=[_verdicts(cid), {}]))
    _fake_scoring(monkeypatch, set())
    assert tuner.main(argv) == 0
    state = tuner.loop.load_state(tmp_path / "apl", {})
    assert tuner.plateaued(state)
    assert state["incumbent"] == start
    return argv, guard, cid


def _damage_evidence(tmp_path, monkeypatch, guard, cid, problem):
    if problem == "summary":
        (guard.out_dir / "cands" / cid / corpus.TRIPS_JSON).write_text("{}", encoding="utf-8")
    elif problem == "missing":
        monkeypatch.setattr(corpus, "report_path", Mock(return_value=tmp_path / "missing.json"))
    elif problem == "other_candidate":
        _write_report(guard, "other", "c", {"base": _variant(10), "cand": _variant(10)})
        corpus.report_path(guard, cid, "c").write_bytes(corpus.report_path(guard, "other", "c").read_bytes())
    else:
        variants = {"base": _variant(10), "cand": _variant(18)} if problem == "over_limit" else {}
        _write_report(guard, cid, "c", variants)


@pytest.mark.parametrize("problem", ["missing", "empty", "over_limit", "summary", "other_candidate"])
def test_plateau_rechecks_the_winner_before_export(tmp_path, monkeypatch, problem):
    argv, guard, cid = _winning_campaign(tmp_path, monkeypatch)
    _damage_evidence(tmp_path, monkeypatch, guard, cid, problem)
    target = tmp_path / "target.yaml"
    target.write_text("unchanged", encoding="utf-8")
    with pytest.raises(SystemExit, match="corpus"):
        tuner.main([*argv, "--apply-to", str(target)])
    assert target.read_text(encoding="utf-8") == "unchanged"


def test_valid_plateau_reuses_reports_without_scoring_or_rendering(tmp_path, monkeypatch):
    argv, _, _ = _winning_campaign(tmp_path, monkeypatch)
    monkeypatch.setattr(corpus, "score", Mock(side_effect=AssertionError))
    monkeypatch.setattr(tuner.loop, "run_candidate", Mock(side_effect=AssertionError))
    target = tmp_path / "target.yaml"
    target.touch()
    assert tuner.main([*argv, "--apply-to", str(target)]) == 0
    assert yaml.safe_load(target.read_text(encoding="utf-8"))[tuner.TABLE_KEY] == "speech.loud fill_db=3"


@pytest.mark.parametrize("method, lag", [("xcorr_head", 0), ("gcc_phat_spans", 100000)])
def test_plateau_refuses_replaced_alignment_evidence(tmp_path, monkeypatch, method, lag):
    monkeypatch.setenv(pair_alignment.METHOD_ENV, pair_alignment.ALIGN_GCC)
    argv, guard, cid = _winning_campaign(tmp_path, monkeypatch)
    variants = {"base": _variant(10), "cand": _variant(10)}
    for variant in variants.values():
        variant["alignment"] = pair_alignment.Alignment(method, lag, lag, 1, corpus.MEASURED[method]).as_dict()
    _write_report(guard, cid, "c", variants)
    export = Mock(return_value="")
    monkeypatch.setattr(tuner, "write_table", export)
    with pytest.raises(SystemExit, match="no scored comparisons"):
        tuner.main(argv)
    export.assert_not_called()


@pytest.mark.parametrize("rounds", ["0", "1"])
def test_campaign_pins_the_effective_alignment_method(tmp_path, monkeypatch, rounds):
    argv = _campaign(tmp_path, monkeypatch) + ["--rounds", rounds]
    monkeypatch.delenv(pair_alignment.METHOD_ENV, raising=False)
    assert tuner.main(argv) == 0
    monkeypatch.setenv(pair_alignment.METHOD_ENV, pair_alignment.DEFAULT_METHOD)
    assert tuner.main(argv) == 0
    monkeypatch.setenv(pair_alignment.METHOD_ENV, pair_alignment.ALIGN_LEGACY)
    with pytest.raises(SystemExit, match="campaign"):
        tuner.main(argv)


@pytest.mark.parametrize("foreign_state", [False, True])
def test_unowned_candidate_scores_cannot_start_a_campaign(tmp_path, monkeypatch, foreign_state):
    argv = _campaign(tmp_path, monkeypatch)
    folder = tmp_path / "apl"
    (folder / "cands").mkdir(parents=True)
    (folder / "cands" / "old.json").write_text("{}", encoding="utf-8")
    if foreign_state:
        tuner.loop.save_state(folder, {"incumbent": {}, "rounds": [], "candidates": {}})
    with pytest.raises(SystemExit, match="fresh --out"):
        tuner.main(argv)


@pytest.mark.parametrize("changed", ["config", "calibration"])
def test_inherited_inputs_invalidate_a_plateau_before_export(tmp_path, monkeypatch, changed):
    argv = _campaign(tmp_path, monkeypatch)
    monkeypatch.setattr(tuner.loop, "REPO", tmp_path)
    config = tmp_path / tuner.loop.tune.CONFIG_YAML
    config.write_text("two_pass_control_audibility: relative", encoding="utf-8")
    record = {"id": "listener", "loud_frames_spl": 82.8}
    monkeypatch.setattr(auditory, "PLAYBACK_CALIBRATION", record)
    assert tuner.main(argv) == 0
    if changed == "config":
        config.write_text("two_pass_control_audibility: ear", encoding="utf-8")
    else:
        record["loud_frames_spl"] = 80.0
    export = Mock()
    monkeypatch.setattr(tuner, "write_table", export)
    with pytest.raises(SystemExit, match="campaign"):
        tuner.main([*argv, "--apply-to", str(config)])
    export.assert_not_called()


def test_failed_render_resumes_on_the_same_move(tmp_path, monkeypatch):
    argv = _campaign(tmp_path, monkeypatch) + ["--knobs", "fill_db", "--directions", "up"]
    attempts = []

    def judge(_args, _engine, everything, _tapes, _out, state, *_):
        move = list(everything)[1]
        attempts.append(move)
        if len(attempts) == 1:
            state["failed"] = {move: {"t": "failed"}}
        return {}

    monkeypatch.setattr(tuner.loop, "run_and_judge", judge)
    with pytest.raises(SystemExit, match="render"):
        tuner.main(argv)
    assert not (tmp_path / "apl" / tuner.TABLE_JSON).exists()
    assert tuner.main(argv) == 0
    assert attempts == [attempts[0]] * 2


@pytest.mark.parametrize("changed", ["tapes", "corpus", "audibility"])
def test_changed_campaign_cannot_apply_a_saved_plateau(tmp_path, monkeypatch, changed):
    argv = _campaign(tmp_path, monkeypatch)
    assert tuner.main(argv) == 0
    config = tmp_path / "config.yaml"
    config.write_text("keep: true", encoding="utf-8")
    if changed == "audibility":
        argv.extend(["--audibility", "ear"])
    else:
        (tmp_path / f"{changed}.json").write_text(json.dumps({"new": str(config)}), encoding="utf-8")
    with pytest.raises(SystemExit, match="campaign"):
        tuner.main([*argv, "--apply-to", str(config)])
    assert config.read_text(encoding="utf-8") == "keep: true"


def test_zero_override_beats_a_previous_repository_winner():
    repo = 'two_pass_control_table: "speech.loud noise_bias=1"'
    start = tuner.start_settings(SimpleNamespace(start="{}"))
    for settings in (start, tuner.baseline_of({tuner.TABLE_KEY: "music.loud fill_db=3"})):
        text = checks.materialise_config(repo, "auto_pure_linear", settings)
        assert yaml.safe_load(text)[tuner.TABLE_KEY] == ""
        assert not checks.validate_overrides(settings)


@pytest.mark.parametrize("value", [None, False, 0, [], {}])
def test_start_rejects_non_string_tables_before_candidate_defaults(value):
    args = SimpleNamespace(start=json.dumps({tuner.TABLE_KEY: value}))
    with pytest.raises(ValueError, match=tuner.TABLE_KEY):
        tuner.start_settings(args)


def test_failed_cell_stays_pending_until_it_can_be_judged(tmp_path, monkeypatch):
    _fake_loop(monkeypatch, None)
    args = SimpleNamespace(engine="apl", ranking={}, floors=None, corpus_guard=None)
    state = tuner.new_state(SimpleNamespace(cells="speech.loud", knobs="fill_db", directions="up"), {})
    move = next(iter(tuner.cell_moves({}, ("speech", "loud"), tuner.search_moves(state))))
    state["failed"] = {move: {"t": "failed"}}
    with pytest.raises(SystemExit, match="render"):
        tuner.run_cell_round(args, {"t": "t.mp4"}, tmp_path, state, 1)
    assert not tuner.plateaued(state)
    assert state["rounds"] == []


def test_a_positive_median_is_not_three_wins():
    entries = [{"offsets": {"fill_db": 6}, "pure": True, "blocked": [], "margin": m} for m in (1, 1, -1)]
    assert learn.knob_choice(entries, "fill_db", 3)["offset"] == 0
    assert learn.knob_choice(entries, "fill_db", 2)["offset"] == 6


def test_parent_and_child_roots_count_one_result(tmp_path):
    result = tmp_path / "work" / "tape" / "result.json"
    result.parent.mkdir(parents=True)
    result.touch()
    assert learn.find_results([tmp_path, result.parent.parent, result.parent]) == [result]


def test_two_presets_on_one_group_cannot_supply_two_wins(tmp_path):
    presets = dict.fromkeys(("x", "y"), {"overrides": {"pause_floor_fill_db": 24}})
    group = {"incumbent": {"readings": {learn.EXCESS_READINGS[0]: 20}}, "candidates": dict.fromkeys(presets, {"margin": 1})}
    path = tmp_path / "result.json"
    path.write_text(json.dumps({"groups": [group]}), encoding="utf-8")
    cells = learn.collect([path], presets, {"pause_floor_fill_db": 18})
    assert learn.choices(cells, min_wins=2)[("speech", "loud")]["fill_db"]["offset"] == 0


def test_table_preflight_uses_the_app_grammar():
    invalid = {tuner.TABLE_KEY: "speech.loud noise_bias=1_0"}
    assert checks.validate_overrides(invalid)
    assert not checks.validate_overrides({tuner.TABLE_KEY: "speech.loud noise_bias=1.0"})
