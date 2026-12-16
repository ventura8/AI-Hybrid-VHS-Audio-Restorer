"""Campaign evidence must describe the same, aligned inputs on both sides."""

import json
from types import SimpleNamespace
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
        corpus.baseline_failed(guard, "apl", Mock())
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


@pytest.mark.parametrize("method", pair_alignment.ALIGN_METHODS)
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("side", ["base", "cand"])
def test_each_aligner_accepts_only_lags_inside_its_search(tmp_path, monkeypatch, method, sign, side):
    monkeypatch.setenv(pair_alignment.METHOD_ENV, method)
    guard = _guard(tmp_path)
    variants = {"base": _variant(10), "cand": _variant(10)}
    for variant in variants.values():
        variant["alignment"] = pair_alignment.Alignment(method, 0, 0, 1, corpus.MEASURED[method]).as_dict()
    for distance in (pair_alignment.MAX_LAG, pair_alignment.MAX_LAG + 1):
        lag = sign * distance
        variants[side]["alignment"] = pair_alignment.Alignment(method, lag, lag, 1, corpus.MEASURED[method]).as_dict()
        _write_report(guard, "move", "c1", variants)
        expected = [] if distance == pair_alignment.MAX_LAG else [[corpus.UNSCORED, None, None]]
        assert corpus.clip_rows(guard, "move", "c1") == expected


@pytest.mark.parametrize("method", pair_alignment.ALIGN_METHODS)
def test_matching_pair_from_another_aligner_is_unscored(tmp_path, monkeypatch, method):
    other = next(name for name in pair_alignment.ALIGN_METHODS if name != method)
    monkeypatch.setenv(pair_alignment.METHOD_ENV, method)
    guard = _guard(tmp_path)
    variants = {"base": _variant(10), "cand": _variant(10)}
    for variant in variants.values():
        variant["alignment"] = pair_alignment.Alignment(other, 0, 0, 1, corpus.MEASURED[other]).as_dict()
    _write_report(guard, "move", "c1", variants)
    assert corpus.clip_rows(guard, "move", "c1") == [[corpus.UNSCORED, None, None]]


def test_guard_pins_the_scorer_and_reader_to_the_same_method(tmp_path, monkeypatch):
    template = _guard(tmp_path)
    manifest = tmp_path / "corpus.json"
    manifest.write_text(json.dumps(template.clips), encoding="utf-8")
    args = SimpleNamespace(corpus=manifest, grid=None, corpus_max_trips=0, parallel=1)
    monkeypatch.setattr(corpus, "load_constraints", lambda _: template.constraints)
    monkeypatch.setenv(pair_alignment.METHOD_ENV, pair_alignment.ALIGN_GCC)
    guard = corpus.guard_from_args(args, tmp_path, template.baseline)
    monkeypatch.setenv(pair_alignment.METHOD_ENV, pair_alignment.ALIGN_LEGACY)
    launch = Mock()
    corpus.score(guard, (guard.baseline[0], "move"), ["c1"], launch=launch)
    assert launch.call_args.kwargs["env"][pair_alignment.METHOD_ENV] == pair_alignment.ALIGN_GCC
    _write_report(guard, "move", "c1", {"base": _variant(10), "cand": _variant(10)})
    assert corpus.clip_rows(guard, "move", "c1") == []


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


@pytest.mark.parametrize("stem", ["mid", "en_mid"])
def test_worn_detector_expectations_follow_each_draw(tmp_path, monkeypatch, stem):
    rows = [{"name": f"{stem}00_worn_m09", "hum_present": value, "degraded": str(value)} for value in (True, False)]
    (tmp_path / "manifest.json").write_text(json.dumps({"languages": {"en": rows}}), encoding="utf-8")
    other_damage = dict.fromkeys(("clicks", "dropouts", "drift", "dc"), True)
    monkeypatch.setattr(check, "_detections", lambda path: {**other_damage, "hum": path.name == "True"})
    hits, counts = check._coverage_matrix(tmp_path, {"worn_m09"})
    assert counts == {"worn": 1, "worn_no_hum": 1}
    assert check._report_coverage(hits, counts) == 0
    assert check._blind_classes(hits, counts) == []


def _hum_report(tmp_path, monkeypatch, variant, present):
    name = "en_mid00_" + variant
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
    expected = variant.partition("_")[0]
    assert results[on]["trade"][0]["class"] == expected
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


@pytest.mark.parametrize("kind", ["speech", "music", "musicled", "musiconly", "low_level"])
def test_missing_recording_with_underscores_invalidates_class_medians(tmp_path, kind):
    variant = f"{kind}_m15"
    records = [{"name": f"{stem}00_{variant}"} for stem in ("mid", "en_mid")]
    manifest = {"languages": {"en": records}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    args = SimpleNamespace(fixtures_dir=tmp_path, limit=2)
    expected = check._selected_fixtures(args, [variant])
    row = _trade(language="en", fixture=records[0]["name"], **{"class": kind})
    results = {"on": {"trade": [row]}, "off": {"trade": [row]}}
    assert len(expected) == 2
    assert check._trade_medians(results, "on", "off", (kind,), expected) == (None,) * 4
    score = {"lsd_db": 1, "alignment": _trade()["alignment"]}
    report = {"fixture": records[1]["name"], "language": "en", "scores": {MODE: score}}
    assert check._reference_rows([report])[0]["class"] == kind


@pytest.mark.parametrize("variant", ["speech_m15_hum", "worn_m09", "low_level_m15", "wow_defect_m15_d00", "pump_strong_m15_d100"])
def test_digits_before_a_stem_underscore_are_not_the_segment_index(variant):
    record = {"name": f"take12_en_mid00_{variant}"}
    assert score_reference._select([record], [variant], 1) == [record]
    assert check._class_of(record["name"]) == variant.partition("_m")[0]


def test_missing_draw_cannot_disappear_from_both_sides_of_a_comparison(tmp_path):
    variants = ["wow_defect_m15_d00", "wow_defect_m15_d01"]
    names = ["mid00_" + variants[0], "take12_en_mid00_" + variants[1]]
    manifest = {"languages": {"en": [{"name": name} for name in names]}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    expected = check._selected_fixtures(SimpleNamespace(fixtures_dir=tmp_path, limit=1), variants)
    row = _trade(language="en", fixture=names[0], **{"class": "wow_defect"})
    results = {"on": {"trade": [row]}, "off": {"trade": [row]}}
    assert check._trade_medians(results, "on", "off", ("wow_defect",), expected) == (None,) * 4
    assert expected == {("en", names[0]), ("en", names[1])}
    assert check._family_of(names[1]) == "wow_defect"


@pytest.mark.parametrize("alignment", [None, {"status": "abstained", "lag_samples": None}, {"status": "ok", "lag_samples": None}])
def test_secondary_table_omits_unmeasured_reference_scores(alignment):
    score = {"lsd_db": 1, "si_sdr_db": 9, "alignment": alignment}
    report = {"fixture": NAME, "language": "en", "scores": {MODE: score}}
    assert check._reference_rows([report]) == []
