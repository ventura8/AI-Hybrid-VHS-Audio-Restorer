"""The run's status line at the bottom of the console (`modules/run_status.py`)."""

import io

import pytest

from modules import run_status


class _Tty(io.StringIO):
    def isatty(self):
        return True


@pytest.fixture(name="tty")
def _tty_stdout(monkeypatch):
    """A terminal-like stdout, set from the test body (pytest's capture puts its own back when the body starts)."""
    out = _Tty()

    def use():
        monkeypatch.setattr(run_status.sys, "stdout", out)
        return out

    yield use
    monkeypatch.setattr(run_status, "_RUN", None)


@pytest.mark.usefixtures("tty")
def test_a_file_moves_by_its_steps_and_its_stage_bar():
    run_status.begin([100.0, 300.0])
    run_status.begin_file(0)
    assert run_status._RUN.fraction() == 0.0
    run_status.note_log("  [Step 2/4] Denoise...")
    run_status.note_percent(50.0)
    assert run_status._RUN.file_fraction() == pytest.approx(0.375)
    assert run_status._RUN.fraction() == pytest.approx(100 * 0.375 / 400)


@pytest.mark.usefixtures("tty")
def test_a_finished_file_counts_whole():
    run_status.begin([100.0, 300.0])
    run_status.begin_file(0)
    run_status.note_log("[Step 2/4]")
    run_status.end_file()
    run_status.begin_file(1)
    assert run_status._RUN.fraction() == pytest.approx(0.25)
    assert "files 1/2" in run_status.line()


@pytest.mark.usefixtures("tty")
def test_the_line_shows_an_eta_once_one_percent_is_done(monkeypatch):
    run_status.begin([100.0])
    monkeypatch.setattr(run_status._RUN, "started", 1000.0)
    monkeypatch.setattr(run_status.time, "time", lambda: 1100.0)
    assert run_status.line(0.0).endswith("ETA --:--:--")
    assert run_status.line(0.25).endswith("ETA 0:05:00")
    assert "elapsed 0:01:40" in run_status.line(0.25)


def test_redraw_and_suffix_draw_only_on_a_terminal(tty, monkeypatch):
    out = tty()
    run_status.begin([10.0])
    run_status.redraw()
    assert "Total" in out.getvalue()
    assert run_status.suffix(200).startswith(" | Total")
    assert run_status.suffix(5) == ""
    monkeypatch.setattr(run_status.sys, "stdout", io.StringIO())
    assert run_status.suffix(200) == ""
    run_status.redraw()


def test_nothing_is_tracked_without_a_run(tty, monkeypatch):
    monkeypatch.setattr(run_status, "_RUN", None)
    run_status.begin_file(0)
    run_status.end_file()
    run_status.note_log("[Step 1/4]")
    run_status.note_percent(10)
    out = tty()
    run_status.redraw()
    assert out.getvalue() == ""
    assert run_status.suffix(200) == ""


def test_a_child_publishes_and_the_parent_reads_the_batch(tmp_path, monkeypatch):
    progress = tmp_path / "a.progress"
    monkeypatch.setenv(run_status.PROGRESS_ENV, str(progress))
    run_status.begin([60.0])
    run_status.begin_file(0)
    run_status.note_log("[Step 3/4]")
    assert run_status.read_fraction(progress) == pytest.approx(0.5)
    monkeypatch.setattr(run_status, "_RUN", None)
    batch = run_status.Batch({"a": 60.0, "b": 60.0, "c": 120.0}, {"a": progress, "b": tmp_path / "none"})
    batch.finished.add("c")
    assert batch.fraction() == pytest.approx((30.0 + 0.0 + 120.0) / 240.0)
    assert "files 1/3" in batch.line()


def test_a_broken_progress_file_reads_zero(tmp_path):
    (tmp_path / "p").write_text("x", encoding="utf-8")
    assert run_status.read_fraction(tmp_path / "p") == 0.0
    assert run_status.format_duration(3725) == "1:02:05"


def test_the_batch_status_draws_from_its_thread(tty, monkeypatch):
    monkeypatch.setattr(run_status, "POLL_S", 0.01)
    out = tty()
    batch = run_status.Batch({"a": 10.0})
    with run_status.BatchStatus(batch) as status:
        status.draw()
    assert "files 0/1" in out.getvalue()


@pytest.mark.usefixtures("tty")
def test_an_unknown_length_counts_as_one_second():
    run_status.begin([None, 0, 5.0])
    assert run_status._RUN.durations == [1.0, 1.0, 5.0]
    run_status.begin_file(7)
    assert run_status._RUN.current_s == 1.0


def test_a_new_batch_drops_an_earlier_batch_s_progress_files(tmp_path):
    from pathlib import Path

    import restore_audio_hybrid

    video = Path("tape.mov")
    stale = restore_audio_hybrid.progress_path(tmp_path, video)
    stale.write_text("1.0", encoding="utf-8")
    batch = restore_audio_hybrid._batch_status({video: 10.0}, tmp_path)
    assert not stale.exists()
    assert batch._file_fraction(video) == 0.0
    restore_audio_hybrid._drop_progress(tmp_path)


def test_a_child_starts_without_an_earlier_progress_file(tmp_path):
    from pathlib import Path
    from unittest.mock import MagicMock, patch

    import restore_audio_hybrid

    video = Path("tape.mov")
    stale = restore_audio_hybrid.progress_path(tmp_path, video)
    stale.write_text("1.0", encoding="utf-8")
    seen = []
    with patch("restore_audio_hybrid.subprocess.run", side_effect=lambda *_a, **_k: seen.append(stale.exists()) or MagicMock(returncode=0)):
        restore_audio_hybrid._restore_in_child(video, tmp_path)
    assert seen == [False]


def test_console_writes_take_the_status_line_s_lock(monkeypatch):
    import restore_audio_hybrid
    from modules import utils

    held = []
    out = _Tty()
    out.write = lambda text: held.append(run_status._LOCK.locked()) or len(text)
    monkeypatch.setattr(run_status.sys, "stdout", out)
    monkeypatch.setattr(utils.sys, "stdout", out)
    monkeypatch.setattr(restore_audio_hybrid.sys, "stdout", out)
    restore_audio_hybrid._say("line")
    utils._print_log_message("message")
    assert held
    assert all(held)
