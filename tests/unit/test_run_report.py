"""What a run tells the text interface (modules/run_report.py, and where the app calls it)."""

import json
from pathlib import Path

import pytest

import restore_audio_hybrid
from modules import run_report, run_status


@pytest.fixture(name="target")
def _target(tmp_path):
    target = tmp_path / "report.json"
    run_report.begin(["a.mp4", "b.mp4"], {run_report.REPORT_ENV: str(target)})
    yield target
    run_report.begin([], {})


def test_nothing_is_written_without_the_variable(tmp_path):
    run_report.begin(["a.mp4"], {})
    run_report.file_state("a.mp4", run_report.RUNNING)
    run_report.progress(0.5, 1, 1)
    assert not list(tmp_path.iterdir())


def test_states_and_progress(target):
    assert [item["state"] for item in run_report.read(target)["files"]] == ["queued", "queued"]
    run_report.file_state("a.mp4", run_report.RUNNING)
    run_report.result("a.mp4", True)
    run_report.result(Path("b.mp4"), False)
    assert [item["state"] for item in run_report.read(target)["files"]] == ["done", "failed"]
    run_report._ACTIVE["report"].written = float("-inf")
    run_report.progress(0.25, 10.0, 30.0, "Restoring")
    run_report.progress(0.99, 11.0, 1.0, "too soon to write")
    data = run_report.read(target)
    assert (data["fraction"], data["left_s"], data["activity"]) == (0.25, 30.0, "Restoring")


def test_a_report_that_cannot_be_written_is_skipped(target, monkeypatch):
    monkeypatch.setattr(run_report.os, "replace", lambda *_: (_ for _ in ()).throw(PermissionError()))
    run_report.result("a.mp4", True)
    assert run_report.read(target)["files"][0]["state"] == "queued"


def test_a_missing_or_damaged_report_reads_empty(tmp_path):
    assert run_report.read(tmp_path / "none.json") == {}
    (tmp_path / "bad.json").write_text("[1]", encoding="utf-8")
    assert run_report.read(tmp_path / "bad.json") == {}
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    assert run_report.read(tmp_path / "bad.json") == {}


def test_a_batch_reports_its_children(target):
    run_report._ACTIVE["report"].written = float("-inf")
    batch = run_status.Batch({"a": 1.0, "b": 1.0}, finished={"a"})
    batch.report()
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["fraction"] == 0.5
    assert data["activity"] == "1 of 2 files finished"


def test_a_batch_child_does_not_overwrite_the_report(monkeypatch, tmp_path):
    monkeypatch.setenv(run_report.REPORT_ENV, "somewhere")
    assert run_report.REPORT_ENV not in restore_audio_hybrid._child_env(Path("a.mp4"), tmp_path, alone=True)


def test_the_file_list_argument(tmp_path):
    listed = tmp_path / "files.txt"
    listed.write_text("a b.mp4\nc.mp4\n", encoding="utf-8")
    argv = ["app", "x.mp4", "--files-from", str(listed), "y.mp4"]
    assert restore_audio_hybrid._expand_file_list(argv) == ["app", "x.mp4", "a b.mp4", "c.mp4", "y.mp4"]
    assert restore_audio_hybrid._expand_file_list(["app", "--files-from"]) == ["app", "--files-from"]
