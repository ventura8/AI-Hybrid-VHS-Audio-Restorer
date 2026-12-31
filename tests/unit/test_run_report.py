"""What a run tells the text interface (modules/run_report.py, and where the app calls it)."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import restore_audio_hybrid
from modules import file_list, run_report, run_status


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


def test_states_and_progress(target, monkeypatch):
    assert [item["state"] for item in run_report.read(target)["files"]] == ["queued", "queued"]
    run_report.file_state("a.mp4", run_report.RUNNING)
    run_report.result("a.mp4", True)
    run_report.result(Path("b.mp4"), False)
    assert [item["state"] for item in run_report.read(target)["files"]] == ["done", "failed"]
    monkeypatch.setattr(run_report._ACTIVE["report"], "written", float("-inf"))
    monkeypatch.setattr(run_report.time, "monotonic", lambda: 100.0)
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


def test_a_batch_reports_its_children(target, monkeypatch):
    monkeypatch.setattr(run_report._ACTIVE["report"], "written", float("-inf"))
    batch = run_status.Batch({"a": 1.0, "b": 1.0}, finished={"a"})
    batch.report()
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["fraction"] == 0.5
    assert data["activity"] == "1 of 2 files finished"


def test_a_batch_child_does_not_overwrite_the_report(monkeypatch, tmp_path):
    monkeypatch.setenv(run_report.REPORT_ENV, "somewhere")
    assert run_report.REPORT_ENV not in restore_audio_hybrid._child_env(Path("a.mp4"), tmp_path, alone=True)


def test_the_end_of_a_file_is_written_again_after_a_refusal(target, monkeypatch):
    refusals, replace = [PermissionError(), PermissionError()], run_report.os.replace

    def busy(source, destination):
        if refusals:
            raise refusals.pop()
        replace(source, destination)

    monkeypatch.setattr(run_report.os, "replace", busy)
    run_report.result("a.mp4", True)
    assert run_report.read(target)["files"][0]["state"] == "done"


def test_a_failed_file_carries_its_own_last_error(target):
    run_status.note_log("  [Error] of an earlier file")
    run_report.file_state("a.mp4", run_report.RUNNING)
    run_report.result("a.mp4", False)
    run_report.file_state("b.mp4", run_report.RUNNING)
    run_status.note_log("  [Error] No audio track")
    run_report.result("b.mp4", False)
    assert [item["error"] for item in run_report.read(target)["files"]] == ["", "No audio track"]


def test_the_file_list_argument(tmp_path):
    listed = tmp_path / "files.txt"
    listed.write_text("a b.mp4\nc.mp4\n", encoding="utf-8-sig")
    argv = ["app", "x.mp4", "--files-from", str(listed), "y.mp4"]
    assert file_list.expand(argv) == ["app", "x.mp4", "a b.mp4", "c.mp4", "y.mp4"]
    assert file_list.expand(["app", "--files-from"]) == ["app", "--files-from"]


def test_a_name_with_a_line_break_survives_the_list(tmp_path):
    listed = tmp_path / "files.json"
    file_list.write(listed, ["holiday\n1994.mp4", Path("b.mp4")])
    assert file_list.expand(["app", file_list.FLAG, str(listed)]) == ["app", "holiday\n1994.mp4", "b.mp4"]


@pytest.mark.parametrize("content", [None, b"\xff\xfe\x00", b"{}", b"["])
def test_a_list_that_cannot_be_read_ends_with_nothing_ran(tmp_path, monkeypatch, capsys, content):
    listed = tmp_path / "files.json"
    if content is not None:
        listed.write_bytes(content)
    monkeypatch.setattr(sys, "argv", ["app", file_list.FLAG, str(listed)])
    assert restore_audio_hybrid.main() == restore_audio_hybrid.EXIT_NOTHING_RAN
    assert "cannot be read" in capsys.readouterr().out


def test_a_list_is_read_from_the_temp_folder_or_the_current_one_only(tmp_path, monkeypatch):
    here, temp = tmp_path / "here", tmp_path / "temp"
    for folder in (here, temp):
        folder.mkdir()
        (folder / "files.txt").write_text("a.mp4\n", encoding="utf-8")
    monkeypatch.setattr(file_list.tempfile, "gettempdir", lambda: str(temp))
    monkeypatch.chdir(here)
    assert file_list.read("files.txt") == file_list.read(temp / "files.txt") == ["a.mp4"]
    with pytest.raises(ValueError, match="outside"):
        file_list.read(tmp_path / "files.txt")


def test_a_skipped_file_and_one_restored_by_a_child_have_a_reason(target, tmp_path):
    run_report.file_state("a.mp4", run_report.RUNNING)
    run_status.note_log("  [Skip] a.mp4: no audio")
    run_report.result("a.mp4", False)
    log = tmp_path / "b.log"
    log.write_text("[Error] first\n[Error] The disk is full\nbye\n", encoding="utf-8")
    run_report.result("b.mp4", False, run_report.reason_in(log))
    assert [item["error"] for item in run_report.read(target)["files"]] == ["a.mp4: no audio", "The disk is full"]
    assert run_report.reason_in(tmp_path / "none.log") == ""


def test_files_that_fail_side_by_side_keep_their_own_reasons(target):
    names = ("a.mp4", "b.mp4")
    run_report.said("[Error] of the parent")
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda name: [run_report.result(name, False, f"{name} broke") for _ in range(20)], names))
    assert [item["error"] for item in run_report.read(target)["files"]] == [f"{name} broke" for name in names]
    run_report.result("b.mp4", False, "")
    assert run_report.read(target)["files"][1]["error"] == ""
