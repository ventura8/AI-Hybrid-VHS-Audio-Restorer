"""The text interface on Textual's test terminal: adding files every way, a run, stopping and leaving (modules/tui/app.py)."""

import asyncio
import os
import time
from pathlib import Path

import pytest
from textual import events
from textual.widgets import Button, DataTable, OptionList

from modules import better_stack
from modules.tui import app as tui
from modules.tui import dialogs, file_queue, running, shell, theme, wording
from modules.tui.browse import DRIVES, Browser


class FakeRun:
    """A run the test moves on by hand."""

    refuses = False

    def __init__(self, files):
        self.files, self.started, self.stop_asked = list(files), time.time(), None
        self.code, self.lines, self.said, self.closed = None, [], {}, False

    def start(self):
        if self.refuses:
            raise OSError("no more processes")

    def drain(self):
        lines, self.lines = self.lines, []
        return lines

    def report(self):
        return self.said

    def exit_code(self):
        return self.code

    def stop(self):
        self.stop_asked, self.code = 1.0, 1

    def close(self):
        self.closed = True

    def states(self, *states, **more):
        self.said = {"files": [{"path": str(path), "state": state} for path, state in zip(self.files, states)], **more}


@pytest.fixture(name="tapes")
def _tapes(tmp_path, monkeypatch):
    monkeypatch.setattr(better_stack, "notice_due", lambda: False)
    monkeypatch.setattr(theme.os_accent, "read", lambda: ("#637593", True))
    monkeypatch.setattr(tui, "INPUT_DIR", tmp_path / "input")
    files = [tmp_path / "tape one.mp4", tmp_path / "tape two.mkv"]
    for file in files:
        file.write_bytes(b"0" * 2000)
    return files


def drive(steps, paths=(), size=(110, 34), **options):
    """Runs `steps(app, pilot)` in the interface; returns the app."""

    async def session():
        app = tui.RestorerApp(paths, run_class=options.pop("run_class", FakeRun), **options)
        async with app.run_test(size=size) as pilot:
            await pilot.pause(0.2 if paths else 0)
            await steps(app, pilot)
        return app

    return asyncio.run(session())


async def turn(app, pilot):
    """One tick of the clock."""
    app.tick()
    await pilot.pause()


def test_files_dropped_as_a_paste(tapes):
    async def steps(app, pilot):
        app.post_message(events.Paste(" ".join(f'"{path}"' for path in tapes)))
        await pilot.pause()
        assert list(app.queue.entries) == tapes
        assert app.said == "Added 2 files"
        assert app.query_one("#path").value == ""

    drive(steps)


def test_a_drop_typed_by_the_terminal_needs_no_enter(tapes, monkeypatch):
    monkeypatch.setattr(tui.Burst, "dropped", lambda _self: True)

    async def steps(app, pilot):
        app.query_one("#browse").focus()
        for character in f'"{tapes[0]}"':
            app.post_message(events.Key(character, character))
        await pilot.pause(tui.QUIET_S + 0.3)
        assert list(app.queue.entries) == tapes[:1]

    drive(steps)


def test_a_typed_path_waits_for_enter_and_a_wrong_one_stays_to_be_corrected(tapes, monkeypatch):
    monkeypatch.setattr(tui.Burst, "dropped", lambda _self: False)

    async def steps(app, pilot):
        app.query_one("#path").value = str(tapes[0]) + "x"
        await pilot.pause(tui.QUIET_S + 0.2)
        assert not len(app.queue)
        await pilot.press("enter")
        assert "Not found" in app.said
        assert app.query_one("#path").value.endswith("mp4x")
        await pilot.press("backspace", "enter")
        assert list(app.queue.entries) == tapes[:1]

    drive(steps)


def test_the_input_folder(tapes):
    async def steps(app, pilot):
        await pilot.press("enter")
        assert app.said == "No video files there"
        tui.INPUT_DIR.rmdir()
        tui.INPUT_DIR.write_bytes(b"")
        app._use_input_folder()
        assert "Could not open" in app.said

    drive(steps)
    assert tapes


def test_browsing_marks_videos_and_opens_folders(tapes):
    async def steps(app, pilot):
        app.queue.add(tapes[:1])
        await pilot.press("ctrl+o")
        browser = app.screen
        assert isinstance(browser, Browser)
        listing = browser.query_one(OptionList)
        listing.highlighted = 2
        await pilot.press("enter", "enter", "enter")
        assert browser.marked == tapes[1:]
        await pilot.press("backspace")
        assert browser.folder == tapes[0].parent.parent
        listing.highlighted = 0
        await pilot.press("enter")
        assert browser.folder == tapes[0].parent.parent.parent
        browser.folder = DRIVES
        browser._show()
        browser.action_whole_folder()
        await pilot.press("escape")
        await pilot.press("ctrl+o")
        app.screen.marked = tapes[1:]
        app.screen._show()
        await pilot.click("#add")
        assert list(app.queue.entries) == tapes
        await pilot.press("ctrl+o", "ctrl+a")
        assert "already in the list" in app.said

    drive(steps)


def test_a_run_from_start_to_results(tapes):
    async def steps(app, pilot):
        run = app.run_child
        assert app.phase == shell.RUN
        run.states("done", "running", fraction=0.5, left_s=60.0, elapsed_s=61.0, activity="Restoring")
        run.lines = ["one line", "   [Error] No audio track in this file, so there is nothing to restore"]
        await turn(app, pilot)
        assert "File 2 of 2: tape two.mkv" in app._now_text("Restoring")
        run.states("done", "failed", fraction=1.0)
        os.utime(app.queue.entries[tapes[0]].output, (1, 1))
        run.code = 1
        await turn(app, pilot)
        assert (app.phase, run.closed) == (shell.RESULTS, True)
        assert "1 already restored, 1 failed" in app.said
        assert wording.state_text(app.queue.entries[tapes[1]], app.notes[tapes[1]]) == "Failed: No audio track in this file, ..."
        assert app.unfinished() == tapes[1:]
        app.action_log()
        await pilot.click("#retry")
        assert app.run_child.files == tapes[1:]
        app.run_child.states("done")
        app.run_child.code = 0
        await turn(app, pilot)
        await pilot.click("#quit")

    tapes[0].with_name("tape one" + _suffix() + ".mp4").write_bytes(b"0")
    assert drive(steps, tapes).outcome == running.EXIT_OK


def _suffix():
    return file_queue.OUTPUT_SUFFIX_BY_MODE[file_queue.PROCESS_MODE]


def test_files_added_during_a_run_are_restored_after_it(tapes):
    async def steps(app, pilot):
        first = app.run_child
        app.add_paths(tapes)
        first.states("done")
        first.code = 0
        await turn(app, pilot)
        assert app.run_child is not first
        assert app.run_child.files == tapes[1:]
        app.run_child.states("done")
        app.run_child.code = 0
        await turn(app, pilot)
        app.queue.remove(tapes[1])
        app.add_paths(tapes)
        assert app.phase == shell.QUEUE

    drive(steps, tapes[:1])


def test_the_stop_question(tapes):
    async def steps(app, pilot):
        await pilot.press("ctrl+c")
        assert isinstance(app.screen, dialogs.Question)
        assert app.focused.id == "no"
        await pilot.press("enter")
        assert app.run_child.stop_asked is None
        await pilot.press("ctrl+q", "escape", "ctrl+c")
        run = app.run_child
        await pilot.press("ctrl+c")
        assert run.stop_asked
        await turn(app, pilot)
        assert "Stopped: 2 stopped" in app.said
        await pilot.press("ctrl+c")

    assert drive(steps, tapes).outcome == running.EXIT_FAILED


def test_stopping_with_a_question_open_and_a_run_that_ends_under_it(tapes):
    async def steps(app, pilot):
        app.action_help()
        await pilot.pause()
        app.action_help_quit()
        await pilot.pause()
        assert len(app.screen_stack) == 1
        await turn(app, pilot)
        app._retry()
        await pilot.press("ctrl+c")
        app.run_child.states("done", "done")
        app.run_child.code = 0
        await turn(app, pilot)
        assert (len(app.screen_stack), app.phase) == (1, shell.RESULTS)

    drive(steps, tapes)


def test_quitting_during_a_run(tapes):
    async def steps(_app, pilot):
        await pilot.press("ctrl+q")
        await pilot.click("#yes")

    app = drive(steps, tapes)
    assert app.outcome == running.EXIT_FAILED
    child = app.run_child
    app.shut_down()
    assert child.closed


def test_a_run_that_cannot_start(tapes, monkeypatch):
    monkeypatch.setattr(FakeRun, "refuses", True)

    async def steps(app, _pilot):
        assert "Could not start the restoration: no more processes" in app.said
        assert app.phase == shell.QUEUE

    drive(steps, tapes)


def test_the_diagnostics_notice_comes_before_the_first_run(tapes, monkeypatch):
    monkeypatch.setattr(better_stack, "notice_due", lambda: True)

    async def steps(app, pilot):
        assert isinstance(app.screen, dialogs.Page)
        assert app.phase == shell.QUEUE
        await pilot.press("enter")
        await pilot.pause(0.5)
        assert app.phase == shell.RUN

    drive(steps, tapes)


def test_no_pause_leaves_by_itself(tapes):
    async def steps(app, pilot):
        app.run_child.states("done", "done")
        app.run_child.code = 0
        await turn(app, pilot)

    assert drive(steps, tapes, close_when_done=True).outcome == running.EXIT_OK


def test_help_removing_and_leaving_without_a_run(tapes):
    async def steps(app, pilot):
        await pilot.press("f1")
        await pilot.press("escape")
        app.action_start()
        app.add_paths(tapes)
        app.query_one(DataTable).focus()
        await pilot.press("delete")
        assert list(app.queue.entries) == tapes[1:]
        assert tapes[0].exists()
        app.on_button_pressed(Button.Pressed(Button(id="other")))
        await pilot.press("ctrl+q")

    assert drive(steps).outcome == running.EXIT_NOTHING_RAN


def test_a_narrow_window_drops_the_folder_column_and_the_accent_follows(tapes, monkeypatch):
    async def steps(app, pilot):
        app.add_paths(tapes)
        assert len(app.query_one(DataTable).columns) == 3
        monkeypatch.setattr(theme.os_accent, "read", lambda: ("#FF8C00", False))
        app.on_app_focus()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert app.theme == "system-" + theme.build("#FF8C00", False).name.split("-", 1)[1]
        assert app.current_theme.dark is False

    drive(steps, size=(70, 20))


def test_sizes_and_times_in_words():
    assert [wording.size_text(size) for size in (12, 2048, 1536 * 1024, 5 * 1024**5)] == ["12 B", "2 KB", "1.5 MB", "5120.0 TB"]
    assert "working it out" in wording.progress_text({})
    assert "left" in wording.progress_text({"fraction": 0.5, "left_s": 60.0, "elapsed_s": 60.0})
    assert wording.older(Path("gone"), 1.0) is False
