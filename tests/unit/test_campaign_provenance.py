"""Reusing campaign reports requires the original clip, renders and baseline exclusions."""

import json
from unittest.mock import Mock

import pytest

from modules.ear import pair_alignment
from scripts import autotune_corpus as corpus
from scripts import score_reference
from tests.unit.test_autotune_corpus import _fake_scoring, _guard, _variant, _write_report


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
