"""Fixture campaign checks on synthetic arrays and stubbed scorers."""

import json
import shutil
from collections import Counter, defaultdict
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import build_blend_dataset as blend
from scripts import make_realistic_fixtures_v2 as gen
from scripts import make_realistic_joined_v2 as joined
from scripts import measure_defect_map as measure
from scripts import realistic_defects as defects
from scripts import score_reference
from scripts import validate_fixture_realism as check

NAME = "mid00_speech_m15"
MODE = "auto_pure_linear"


@pytest.mark.parametrize("destination", ["source", ".", "occupied"])
def test_join_refuses_nonempty_destinations_before_removal(tmp_path, monkeypatch, destination):
    source = tmp_path / "source"
    source.mkdir()
    (source / "manifest.json").touch()
    (tmp_path / "occupied").mkdir()
    (tmp_path / "occupied" / "keep").touch()
    remove = Mock()
    monkeypatch.setattr(shutil, "rmtree", remove)
    monkeypatch.setattr(joined, "source_rows", lambda *_: (8000, {}))
    monkeypatch.setattr(joined, "write_manifests", Mock())
    with pytest.raises(ValueError, match="empty"):
        joined.build(source, tmp_path / destination)
    remove.assert_not_called()


def _output(root, language, name, data):
    folder = root / language / MODE / name
    folder.mkdir(parents=True)
    (folder / f"{name}_vhs_{MODE}.wav").write_bytes(data)
    return folder


def test_two_languages_cannot_hide_a_difference(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "measure", lambda *_: {"noise_removed_db": 1})
    results = {"a": {"trade": []}, "b": {"trade": []}}
    for language in ("en", "ro"):
        (tmp_path / language).mkdir()
        (tmp_path / language / f"{NAME}_vhs.wav").touch()
        for side, result in results.items():
            data = side.encode() if language == "en" else b"same"
            folder = _output(tmp_path / side, language, NAME, data)
            check._score_trade_fixture(folder, tmp_path, tmp_path / language, result["trade"])
    assert check._identical_classes(results, "a", "b", None) == []


def test_failed_extraction_cannot_return_a_previous_wav(tmp_path, monkeypatch):
    old = tmp_path / "previous.wav"
    old.write_bytes(b"old")
    monkeypatch.setattr(score_reference.subprocess, "run", Mock(return_value=SimpleNamespace(returncode=1)))
    assert score_reference._extract_audio(tmp_path / "failed.mkv", old) is None
    assert old.read_bytes() == b"old"


def test_reference_reports_the_language(tmp_path, monkeypatch):
    record = {"name": NAME, "clean": "clean", "degraded": "input"}
    (tmp_path / "clean").touch()
    (tmp_path / "input").touch()
    monkeypatch.setattr(score_reference, "score_pair", lambda *_: {"score": 1})
    row = score_reference._score_fixture(record, tmp_path, tmp_path, [], None)
    assert row["language"] == tmp_path.name


@pytest.mark.parametrize("successful", [True, False])
def test_rescore_ignores_previous_outputs(tmp_path, monkeypatch, successful):
    args = SimpleNamespace(work_dir=tmp_path, fixtures_dir=tmp_path, limit=1)
    (tmp_path / "en").mkdir()
    for name in (NAME, "mid01_speech_m15"):
        (tmp_path / "en" / f"{name}_vhs.wav").touch()
        _output(tmp_path / "current", "en", name, b"old")
    current = {"language": "en", "fixture": NAME, "scores": {MODE: {"score": 1}}}
    monkeypatch.setattr(check, "_score", Mock(return_value=[current] if successful else []))
    monkeypatch.setattr(check.sweep, "_git_restore", Mock())
    monkeypatch.setattr(check, "measure", lambda *_: {"noise_removed_db": 1})
    rows = check._rescore("current", args, ["speech_m15"])["trade"]
    assert [row["fixture"] for row in rows] == ([NAME] if successful else [])


def test_ia_no_line_is_not_a_positive_hum_label(tmp_path, monkeypatch):
    monkeypatch.setattr(gen.realistic_hum, "last_plan", lambda: [])
    monkeypatch.setattr(gen.sf, "write", Mock())
    row = gen._write_pair(tmp_path, NAME + "_hum", (np.zeros(1),) * 3, ["tape_noise", "hum"], False, 15)
    assert row["hum_present"] is False
    assert row["defects"] == ["tape_noise"]


def test_detector_hits_are_counted_against_actual_hum(tmp_path, monkeypatch):
    rows = [{"name": NAME + "_hum", "hum_present": value, "degraded": str(value)} for value in (True, False, False)]
    (tmp_path / "manifest.json").write_text(json.dumps({"languages": {"en": rows}}), encoding="utf-8")
    monkeypatch.setattr(check, "_detections", lambda path: {"hum": path.name == "True"})
    hits, counts = check._coverage_matrix(tmp_path, {"speech_m15_hum"})
    assert check._blind_classes(hits, counts) == []
    assert counts["speech_hum"] == 1


def test_existing_ia_manifest_marks_no_line_as_a_negative():
    record = {"defects": ["tape_noise", "hum"], "hum_present": False, "frames": 10, "sample_rate": 10}
    tally = defaultdict(Counter)
    measure._score_events(tally, record, None, {"events": []}, None)
    assert tally["hum"]["absent_files"] == 1


@pytest.mark.parametrize("kind", ["wow_defect", "wow_healthy"])
def test_wow_is_excluded_from_bin_aligned_training(kind):
    assert blend._moves_in_time({"defects": gen.PUMP_WOW_CLASSES[kind]})


def test_combined_floor_gets_the_requested_lift(monkeypatch):
    rate = 1000
    programme = np.full(60 * rate, 0.3, dtype=np.float32)
    noise = np.random.default_rng(42).standard_normal(4 * rate).astype(np.float32)
    monkeypatch.setattr(defects, "PUMP_LONG_LIFT_DB", (10.0, 10.0))
    monkeypatch.setattr(defects, "_envelope", lambda mono, *_: np.ones(len(mono)))
    monkeypatch.setattr(gen, "_record", lambda *_: (programme,) * 3)

    def hiss(kind):
        degraded = gen.degrade_with((programme, programme), rate, noise, 15, (kind,), np.random.default_rng(3))[2]
        return np.mean((degraded - programme) ** 2)

    assert 10 * np.log10(hiss("pumplong") / hiss("steadyfloor")) == pytest.approx(10, abs=0.1)


def test_only_without_draws_is_rejected_before_io(monkeypatch):
    monkeypatch.setattr("sys.argv", ["gen", "--only-wow-pump-classes"])
    with pytest.raises(SystemExit) as stopped:
        gen._parse_args()
    assert stopped.value.code == 2
