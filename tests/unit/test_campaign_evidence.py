"""Campaign evidence must describe the same, aligned inputs on both sides."""

import json
from unittest.mock import Mock

import pytest

from modules.ear import pair_alignment
from scripts import autotune_corpus as corpus
from scripts import score_reference
from scripts import validate_fixture_realism as check
from tests.unit.test_autotune_corpus import _guard, _variant, _write_report
from tests.unit.test_campaign_fixtures import MODE, NAME, _output, _trade


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("value, accepted", [(10, True), (18, False)])
def test_legacy_pairs_with_measured_lags_count_on_both_paths(tmp_path, monkeypatch, cached, value, accepted):
    guard = _guard(tmp_path, max_trips=0)
    monkeypatch.setenv(pair_alignment.METHOD_ENV, pair_alignment.ALIGN_LEGACY)
    variants = {"base": _variant(10), "cand": _variant(value)}
    for label, lag in (("base", 0), ("cand", -219)):
        variants[label]["alignment"] = pair_alignment.Alignment("xcorr_head", lag, lag, 1, "legacy").as_dict()
    for slug in guard.clips:
        _write_report(guard, "move", slug, variants)
    if cached:
        path = guard.out_dir / "cands" / "move" / corpus.TRIPS_JSON
        path.parent.mkdir(parents=True)
        path.write_text('{"trips": {}, "left_out": []}', encoding="utf-8")
    assert corpus.accepts(guard, "apl", ("move", {}), Mock(), {}) is accepted


@pytest.mark.parametrize("lag", [None, float("nan"), "0", True])
def test_unmeasured_lags_cannot_certify_a_pair(tmp_path, lag):
    guard = _guard(tmp_path)
    variants = {"base": _variant(10), "cand": _variant(10)}
    variants["cand"]["alignment"]["lag_samples"] = lag
    _write_report(guard, "move", "c1", variants)
    assert corpus.clip_rows(guard, "move", "c1") == [[corpus.UNSCORED, None, None]]


def test_inconsistent_alignment_methods_do_not_compare(tmp_path):
    guard = _guard(tmp_path)
    variants = {"base": _variant(10), "cand": _variant(10)}
    variants["base"]["alignment"]["method"] = "gcc_phat_spans"
    variants["cand"]["alignment"]["method"] = "xcorr_head"
    _write_report(guard, "move", "c1", variants)
    assert corpus.clip_rows(guard, "move", "c1") == [[corpus.UNSCORED, None, None]]


def test_two_valid_but_different_aligners_do_not_compare(tmp_path):
    guard = _guard(tmp_path)
    variants = {"base": _variant(10), "cand": _variant(10)}
    variants["cand"]["alignment"] = pair_alignment.Alignment("xcorr_head", 0, 0, 1, "legacy").as_dict()
    _write_report(guard, "move", "c1", variants)
    assert corpus.clip_rows(guard, "move", "c1") == [[corpus.UNSCORED, None, None]]


def test_worn_detector_expectations_follow_each_draw(tmp_path, monkeypatch):
    rows = [{"name": "mid00_worn_m09", "hum_present": value, "degraded": str(value)} for value in (True, False)]
    (tmp_path / "manifest.json").write_text(json.dumps({"languages": {"en": rows}}), encoding="utf-8")
    other_damage = dict.fromkeys(("clicks", "dropouts", "drift", "dc"), True)
    monkeypatch.setattr(check, "_detections", lambda path: {**other_damage, "hum": path.name == "True"})
    hits, counts = check._coverage_matrix(tmp_path, {"worn_m09"})
    assert sorted(counts.values()) == [1, 1]
    assert check._report_coverage(hits, counts) == 0
    assert check._blind_classes(hits, counts) == []


def _hum_report(tmp_path, monkeypatch, variant, present):
    name = "mid00_" + variant
    lang = tmp_path / "en"
    lang.mkdir()
    record = {"name": name, "clean": "clean.wav", "degraded": f"{name}_vhs.wav", "hum_present": present}
    (lang / record["clean"]).touch()
    (lang / record["degraded"]).touch()
    monkeypatch.setattr(score_reference, "score_pair", lambda *_: {"lsd_db": 1})
    row = score_reference._score_fixture(record, lang, tmp_path, [], None)
    row["scores"][MODE] = {"lsd_db": 1}
    return row


@pytest.mark.parametrize("variant", ["speech_m15_hum", "music_m15_hum", "worn_m09"])
@pytest.mark.parametrize("present", [False, True])
def test_hum_canceller_must_spare_hum_free_draws(tmp_path, monkeypatch, variant, present):
    report = _hum_report(tmp_path, monkeypatch, variant, present)
    on, off, damaged = check.STAGE_CHECKS[0]
    results = {}
    for config in (on, off):
        _output(tmp_path / config, "en", report["fixture"], b"audio")
        monkeypatch.setattr(check, "measure", Mock(return_value=_trade(deviation=1 if config == on else 0)))
        results[config] = {"trade": check._trade_rows(config, tmp_path, tmp_path, [report])}
    assert check._report_stage(results, on, off, damaged, "hum", key="family") == int(not present)


def test_abstained_trade_cannot_supply_a_stage_measurement(tmp_path, monkeypatch):
    report = _hum_report(tmp_path, monkeypatch, "speech_m15", False)
    _output(tmp_path / "current", "en", report["fixture"], b"audio")
    measure_trade = Mock(return_value=_trade(alignment={"status": "abstained", "lag_samples": None}))
    monkeypatch.setattr(check, "measure", measure_trade)
    assert check._trade_rows("current", tmp_path, tmp_path, [report]) == []
    assert measure_trade.call_args.kwargs["with_alignment"]


@pytest.mark.parametrize("problem", ["language", "fixture", "nonfinite", "duplicate"])
def test_primary_verdict_needs_the_same_measured_fixtures(problem):
    row = _trade(language="en", fixture=NAME, **{"class": "speech"})
    other = {**row, "programme_deviation_db": 1}
    if problem == "nonfinite":
        other["noise_removed_db"] = float("nan")
    else:
        other[problem] = "different"
    worse = [other, other] if problem == "duplicate" else [other]
    results = {"on": {"trade": [row]}, "off": {"trade": worse}}
    assert check._trade_medians(results, "on", "off", None) == (None,) * 4


def test_primary_verdict_checks_selection_within_each_class():
    row = {**_trade(), "fixture": NAME, "language": "en", "class": "speech"}
    results = {"on": {"trade": [row]}, "off": {"trade": [{**row, "programme_deviation_db": 1}]}}
    expected = {("en", NAME), ("en", "mid00_musicled_m15")}
    assert check._trade_medians(results, "on", "off", ("speech",), expected) == (10, 10, 0.1, 1)
    assert check._trade_medians(results, "on", "off", None, expected) == (None,) * 4
    expected.add(("ro", NAME))
    assert check._trade_medians(results, "on", "off", ("speech",), expected) == (None,) * 4
