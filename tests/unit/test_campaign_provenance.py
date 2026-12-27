"""Reusing campaign reports requires the original clip, renders and baseline exclusions."""

import json
from unittest.mock import Mock

import pytest
import yaml

from modules.ear import hiss_floor, pair_alignment, pause_metrics
from scripts import autotune_corpus as corpus
from scripts import score_reference
from scripts import tune_control_curves as tuner
from tests.unit.test_autotune_corpus import _fake_scoring, _guard, _variant, _verdicts, _write_report
from tests.unit.test_campaign_tuning import _campaign, _winning_campaign


@pytest.mark.parametrize("initial", [b"", b'two_pass_control_table: ""\n', b'two_pass_control_table: "speech.loud fill_db=3"\r\n'])
def test_applying_the_winner_to_the_repository_allows_resume_before_plateau(tmp_path, monkeypatch, initial):
    monkeypatch.setattr(tuner.loop, "REPO", tmp_path)
    config = tmp_path / "config.yaml"
    config.write_bytes(b"two_pass_control_audibility: relative\n" + initial)
    line = "speech.loud fill_db=3"
    argv = _campaign(tmp_path, monkeypatch) + ["--table", line, "--max-hours", "0", "--apply-to", str(config)]
    start = tuner.start_settings(tuner._parse_args(argv))
    monkeypatch.setattr(tuner.loop.run_and_judge, "return_value", _verdicts(tuner.loop.candidate_id(start)))
    assert tuner.main(argv) == 0
    assert yaml.safe_load(config.read_bytes())[tuner.TABLE_KEY] == line
    assert not tuner.plateaued(tuner.loop.load_state(tmp_path / "apl", {}))
    assert tuner.main(argv) == 0


@pytest.mark.parametrize("rounds", ["0", "1"])
def test_resume_requires_the_effective_pause_detector(tmp_path, monkeypatch, rounds):
    argv = _campaign(tmp_path, monkeypatch) + ["--rounds", rounds]
    monkeypatch.delenv(pause_metrics.VAD_ENV, raising=False)
    assert tuner.main(argv) == 0
    monkeypatch.setenv(pause_metrics.VAD_ENV, "dsp")
    assert tuner.main(argv) == 0
    monkeypatch.setenv(pause_metrics.VAD_ENV, "silero")
    monkeypatch.setattr(pause_metrics.importlib.util, "find_spec", Mock(return_value=object()))
    with pytest.raises(SystemExit, match="campaign"):
        tuner.main(argv)


@pytest.mark.parametrize("side", ["base", "cand"])
@pytest.mark.parametrize("field", ["pause_vad", "hiss_anchor", "missing"])
def test_mismatched_scoring_cannot_certify_a_winner(tmp_path, monkeypatch, side, field):
    monkeypatch.setenv(pause_metrics.VAD_ENV, "dsp")
    monkeypatch.setattr(hiss_floor, "L_CRIT_DB", 86.8)
    argv, guard, cid = _winning_campaign(tmp_path, monkeypatch)
    variants = {"base": _variant(10), "cand": _variant(10)}
    if field == "missing":
        variants[side].pop("meta")
    else:
        variants[side]["meta"][field] = "silero" if field == "pause_vad" else {"l_crit_db": 75.0}
    _write_report(guard, cid, "c", variants)
    monkeypatch.setattr(tuner, "write_table", Mock(side_effect=AssertionError))
    with pytest.raises(SystemExit, match="no scored comparisons"):
        tuner.main(argv)


@pytest.mark.parametrize("failed", [{"c2": "render failed"}, "c2", None, ["c2", "c2"], ["unknown"], ["c1", "c2", "c3"], [[]]])
@pytest.mark.parametrize("cached", [False, True])
def test_invalid_baseline_cannot_exclude_clips_even_before_a_candidate_summary(tmp_path, failed, cached):
    guard = _guard(tmp_path)
    guard.out_dir.mkdir(parents=True)
    (guard.out_dir / corpus.BASE_FAILED_JSON).write_text(json.dumps({"failed": failed}), encoding="utf-8")
    if cached:
        path = guard.out_dir / "cands" / "move" / corpus.TRIPS_JSON
        path.parent.mkdir(parents=True)
        path.write_text('{"trips": {}, "left_out": []}', encoding="utf-8")
    with pytest.raises(SystemExit, match="baseline"):
        corpus.trips(guard, "apl", ("move", {}), Mock(side_effect=AssertionError))


@pytest.mark.parametrize("field", ["source", "base", "cand"])
@pytest.mark.parametrize("replacement", ["other", None])
def test_each_report_path_must_identify_the_scored_pair(tmp_path, field, replacement):
    guard = _guard(tmp_path)
    _write_report(guard, "move", "c1", {"base": _variant(10), "cand": _variant(10)})
    path = corpus.report_path(guard, "move", "c1")
    report = corpus.read_json(path)
    entry = report["source"] if field == "source" else report["variants"][field]
    if replacement is None:
        entry.pop("path")
    else:
        entry["path"] = str(tmp_path / "other" / path.with_suffix(".wav").name)
    path.write_text(json.dumps(report), encoding="utf-8")
    assert corpus.clip_rows(guard, "move", "c1") == [[corpus.UNSCORED, None, None]]


def _saved_candidate(tmp_path, monkeypatch):
    guard = _guard(tmp_path, max_trips=0)
    _fake_scoring(monkeypatch, {"c2"})
    assert not corpus.accepts(guard, "apl", ("move", {}), Mock(), {})
    monkeypatch.setattr(corpus, "score", Mock(side_effect=AssertionError))
    return guard


def test_a_passing_report_copied_over_a_failure_cannot_certify_a_winner(tmp_path, monkeypatch):
    guard = _saved_candidate(tmp_path, monkeypatch)
    source = corpus.report_path(guard, "move", "c1")
    corpus.report_path(guard, "move", "c2").write_bytes(source.read_bytes())
    with pytest.raises(SystemExit, match="exceeds the trip limit"):
        corpus.recheck_incumbent(guard, "move")
    found = corpus.trips(guard, "apl", ("move", {}), Mock(side_effect=AssertionError))
    assert found == {"c2": [[corpus.UNSCORED, None, None]]}


@pytest.mark.parametrize("left_out", [["c2"], ["unknown"], "c2", None])
def test_candidate_summary_cannot_exclude_a_failed_clip(tmp_path, monkeypatch, left_out):
    guard = _saved_candidate(tmp_path, monkeypatch)
    path = guard.out_dir / "cands" / "move" / corpus.TRIPS_JSON
    path.write_text(json.dumps({"left_out": left_out, "trips": {}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="baseline"):
        corpus.recheck_incumbent(guard, "move")


@pytest.mark.parametrize("record", [{}, {"failed": "c2"}, {"failed": ["c2"]}, {"failed": ["unknown"]}])
def test_resume_requires_matching_baseline_evidence(tmp_path, monkeypatch, record):
    guard = _saved_candidate(tmp_path, monkeypatch)
    (guard.out_dir / corpus.BASE_FAILED_JSON).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(SystemExit, match="baseline"):
        corpus.trips(guard, "apl", ("move", {}), Mock(side_effect=AssertionError))


def test_consistent_baseline_exclusions_survive_resume(tmp_path, monkeypatch):
    guard = _guard(tmp_path, max_trips=0)
    _fake_scoring(monkeypatch, set())
    render = Mock(side_effect=[corpus.renders.RenderFailed("base", {"c2": "failed"}), None])
    assert corpus.trips(guard, "apl", ("move", {}), render) == {}
    assert corpus.trips(guard, "apl", ("move", {}), Mock(side_effect=AssertionError)) == {}


def test_full_reference_metrics_require_a_measured_alignment(monkeypatch):
    signal = score_reference.np.ones(score_reference.STFT_FRAME * 4)
    abstained = pair_alignment.Alignment(pair_alignment.ALIGN_GCC, None, 0, None, pair_alignment.STATUS_ABSTAINED)
    monkeypatch.setattr(score_reference, "_read_mono", lambda _: (signal, 44100))
    monkeypatch.setattr(pair_alignment, "align", lambda *_: (signal, signal, abstained))
    assert score_reference.score_pair("clean.wav", "candidate.wav") is None
