"""The defect-map measurement end to end on tiny files, with the map and the rebuild mocked."""

import json
from collections import defaultdict

import numpy as np
import pytest
import soundfile as sf

from scripts import measure_defect_map as measure

RATE = 8000


def _event(start, end, severity=10.0, audible=True):
    return {"start": start, "end": end, "severity": severity, "meta": {"audible": audible}}


@pytest.fixture(name="mapped")
def fixture_mapped(monkeypatch):
    events = {"click": [_event(100, 110), _event(5000, 5010, 4.0, False)], "hum": [_event(0, 8000)], "clip": [_event(10, 20)]}
    monkeypatch.setattr(measure.defect_map, "events_of", lambda found, kind: found.get(kind, []))
    monkeypatch.setattr(measure.defect_map, "build_defect_map", lambda path, sha: events)
    return events


def _write(path, audio):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, RATE, subtype="FLOAT")


def _dropout_audio():
    audio = np.random.default_rng(0).normal(0, 0.1, 8000)
    audio[1000:1200] = 0.0
    return audio


def _set(tmp_path):
    root = tmp_path / "set"
    clipped = np.random.default_rng(1).normal(0, 0.1, 8000)
    clipped[10:20] = 0.9
    _write(root / "en" / "mid00_dropout_m15_vhs.wav", _dropout_audio())
    _write(root / "en" / "clip_vhs.wav", clipped)
    _write(root / "en" / "noise_vhs.wav", np.random.default_rng(2).normal(0, 0.1, 8000))
    _write(root / "en" / "clean.wav", np.random.default_rng(3).normal(0, 0.1, 8000))
    base = {"frames": 8000, "sample_rate": RATE, "clean": "clean.wav"}
    records = [
        {**base, "name": "mid00_dropout_m15", "degraded": "mid00_dropout_m15_vhs.wav", "defects": ["dropout", "crackle"]},
        {**base, "name": "clip", "degraded": "clip_vhs.wav", "defects": ["clip"]},
        {**base, "name": "noise", "degraded": "noise_vhs.wav", "defects": ["tape_noise", "hum"]},
    ]
    (root / "manifest.json").write_text(json.dumps({"languages": {"en": records}}), encoding="utf-8")
    return root


def _truth():
    return {
        ("en", "mid00_dropout_m15"): {"crackle": [(100, 110)], "dropout": [(1000, 1200)]},
        ("en", "clip"): {"crackle": [(30, 40)], "dropout": [(4000, 4100)]},
    }


EXPECTED = {
    ("meta", "verified_fixtures"): 1,
    ("dropout", "truth"): 1,
    ("click", "hit"): 1,
    ("clip", "hit"): 1,
    ("hum", "present_files"): 1,
    ("hum", "absent_detected"): 2,
    ("click_fa_severity", "count"): 2,
    ("click_truth_severity", "over_6"): 1,
}


def test_measure_tallies_every_kind(tmp_path, mapped, capsys):
    result = measure.measure(_set(tmp_path), _truth())
    assert {key: result[key[0]][key[1]] for key in EXPECTED} == EXPECTED
    assert result["click"]["fa_minutes"] > 0
    assert "en/clip" in capsys.readouterr().out
    assert mapped["click"]


def test_matched_counts_overlaps():
    assert measure.matched([(0, 5)], []) == 0
    assert measure.matched([(0, 5), (50, 60)], [_event(4, 8)]) == 1


def test_coverage_and_audible():
    assert measure.coverage([_event(0, 4)], 8) == 0.5
    assert measure.coverage([], 0) == 0.0
    assert measure.audible([_event(0, 1), _event(0, 1, audible=False)]) == [_event(0, 1)]


def test_draws_follow_the_injectors_stream():
    rng = np.random.default_rng(5)
    mono = np.zeros(RATE * 2)
    twin = measure._clone(rng)
    expected = np.zeros(len(mono), dtype=bool)
    for start, stop in measure._crackle_draws(mono, RATE, rng):
        expected[start:stop] = True
    assert np.array_equal(expected, measure.realistic_defects.inject_crackle(mono, RATE, twin) != 0)
    spans = measure._dropout_draws(mono, RATE, np.random.default_rng(6))
    assert all(RATE // 2 <= lo < hi <= len(mono) - RATE // 2 for lo, hi in spans)
    assert measure._dropout_draws(np.zeros(10), RATE, np.random.default_rng(6)) == []


@pytest.mark.parametrize("label", ["flutter", "wowhealthy", "wowdefect"])
def test_only_defective_wow_counts_as_present(label, mapped):
    tally = defaultdict(lambda: defaultdict(int))
    measure._score_spans(tally, {label}, mapped, RATE)
    assert tally["wow"]["present_files"] == int(label == "wowdefect")


def test_ia_hum_truth_follows_the_draw(mapped):
    tally = defaultdict(lambda: defaultdict(int))
    record = {"frames": RATE, "sample_rate": RATE, "defects": ["hum"], "hum_present": False, "hum_standard": 15625.0}
    measure._score_events(tally, record, None, mapped, None)
    assert tally["hum"]["absent_detected"] == 1
    assert tally["whistle"]["present_files"] == 1


def test_crackle_truth_requires_a_dropout_anchor_in_this_manifest(tmp_path):
    root = _set(tmp_path)
    truth = {**_truth(), ("en", "noise"): {"crackle": [(30, 40)], "dropout": []}}
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert ("en", "noise") in measure.verified_truth(root, manifest, truth)
    manifest["languages"]["en"] = manifest["languages"]["en"][1:]
    assert ("en", "noise") not in measure.verified_truth(root, manifest, truth)


def test_recording_keeps_the_original_output():
    sink = []
    wrapped = measure._recording(lambda mono, rate, rng: "out", lambda mono, rate, rng: [(1, 2)], sink)
    assert wrapped(None, RATE, np.random.default_rng(0)) == "out"
    assert sink == [[(1, 2)]]


def test_rebuild_truth_records_each_language(monkeypatch, tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "catalog_1000.json").write_text("{}", encoding="utf-8")
    fixtures = measure.fixtures
    monkeypatch.setattr(fixtures, "build_noise_bank", lambda *args, **kwargs: "bank")
    monkeypatch.setattr(fixtures, "_discover_languages", lambda root: {"en": ["en.wav"], "de": ["de.wav"], "fr": ["fr.wav"]})
    monkeypatch.setattr(fixtures, "_first_segment", lambda path, frames: path)
    monkeypatch.setattr(fixtures, "inject_crackle", fixtures.inject_crackle, raising=False)
    monkeypatch.setattr(fixtures, "inject_dropouts", fixtures.inject_dropouts, raising=False)

    def build(paths, folder, frames, bank, others, rng):
        fixtures.inject_crackle(np.zeros(RATE), RATE, rng)
        fixtures.inject_dropouts(np.zeros(RATE * 3), RATE, rng)
        return [{"name": "x", "defects": ["crackle", "dropout"]}]

    monkeypatch.setattr(fixtures, "_build_defect_classes", build)
    truth = measure.rebuild_truth(tmp_path / "clean", corpus, {"en", "de"})
    assert set(truth) == {("en", "x"), ("de", "x")}


def test_main_writes_the_result(monkeypatch, tmp_path, capsys):
    root = tmp_path / "set"
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps({"languages": {"en": []}}), encoding="utf-8")
    monkeypatch.setattr(measure, "confined_path", lambda path, flag, must_exist=False: path)
    monkeypatch.setattr(measure, "rebuild_truth", lambda *args: {})
    monkeypatch.setattr(measure, "measure", lambda root, truth: {"meta": {"verified_fixtures": 0}})
    out = tmp_path / "out.json"
    measure.main(["--root", str(root), "--truth-cache", str(tmp_path / "t.json"), "--out", str(out)])
    assert json.loads(out.read_text(encoding="utf-8"))["meta"]["verified_fixtures"] == 0
    assert "verified_fixtures" in capsys.readouterr().out
