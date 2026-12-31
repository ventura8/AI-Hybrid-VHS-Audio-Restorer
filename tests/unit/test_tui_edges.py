"""The text interface where two things happen at once, or nobody is there (modules/tui/app.py, running.py)."""

import pytest

from modules.tui import app as tui
from modules.tui import running, settings, shell
from tests.unit.tui_pilot import FakeRun, drive, turn, two_tapes


@pytest.fixture(name="tapes")
def _tapes(tmp_path, monkeypatch):
    return two_tapes(tmp_path, monkeypatch)


def test_enter_in_a_setting_stays_in_the_setting(tapes):
    async def steps(app, pilot):
        app.push_screen(settings.Type("A number", 3), lambda value: app.say(f"took {value}"))
        await pilot.press("4", "enter")
        assert app.said == "took 4"
        app.push_screen(settings.Type("A text", ""), lambda value: app.say(f"took {value!r}"))
        await pilot.press("enter")
        assert (app.said, app.phase, app.query_one("#path").value) == ("took ''", shell.QUEUE, "")

    async def with_files(app, pilot):
        app.add_paths(tapes)
        await steps(app, pilot)

    drive(with_files)


def test_a_path_typed_by_the_terminal_over_the_help_is_a_drop(tapes):
    async def steps(app, pilot):
        await pilot.press("f1")
        for character in str(tapes[0]):
            app._hear(character)
        await pilot.pause(0.6)
        assert list(app.queue.entries) == tapes[:1]
        app._hear("x")
        await pilot.pause(0.6)
        assert (app.heard, len(app.queue)) == ("", 1)

    drive(steps)


def test_a_file_of_the_run_stays_and_a_result_can_go(tapes):
    async def steps(app, pilot):
        app.action_remove()
        assert (len(app.queue), "stop the run" in app.said) == (2, True)
        app.run_child.states("done", "done")
        app.run_child.code = 0
        await turn(app, pilot)
        assert app.check_action("remove", ()) is True
        app.action_remove()
        app.action_remove()
        assert (len(app.queue), app.phase) == (0, shell.QUEUE)
        app.action_remove()

    drive(steps, tapes)


def test_a_failed_file_dropped_again_runs_after_the_others(tapes):
    async def steps(app, pilot):
        app.run_child.states("failed", "running")
        await turn(app, pilot)
        app.add_paths(tapes[:1])
        app.run_child.states("failed", "done")
        app.run_child.code = 1
        await turn(app, pilot)
        assert (app.phase, app.run_child.files) == (shell.RUN, tapes[:1])

    drive(steps, tapes)


def test_a_next_run_that_cannot_start_leaves_the_files_waiting(tapes, monkeypatch):
    async def steps(app, pilot):
        app.add_paths(tapes[1:])
        monkeypatch.setattr(FakeRun, "refuses", True)
        app.run_child.states("done")
        app.run_child.code = 0
        await turn(app, pilot)
        await turn(app, pilot)
        assert (app.phase, len(app.queue.having("queued"))) == (shell.QUEUE, 1)

    drive(steps, tapes[:1])


def test_a_start_that_fails_with_nobody_there_ends_as_failed(tapes, monkeypatch):
    monkeypatch.setattr(FakeRun, "refuses", True)

    async def steps(_app, pilot):
        await pilot.pause(0.2)

    assert drive(steps, tapes, close_when_done=True).outcome == running.EXIT_FAILED


def test_nothing_to_restore_and_nobody_there_ends(tapes):
    async def steps(_app, pilot):
        await pilot.pause(0.2)

    assert drive(steps, [tapes[0].with_name("missing.mp4")], close_when_done=True).outcome == running.EXIT_NOTHING_RAN


def test_a_file_that_ended_as_the_person_quits_counts(tapes):
    async def steps(app, _pilot):
        app.run_child.states("done")
        app.exit_with_result()

    assert drive(steps, tapes[:1]).outcome == running.EXIT_OK


def test_no_page_waits_for_a_reader_where_nobody_is(tapes, monkeypatch):
    monkeypatch.setattr(running.better_stack, "notice_due", lambda: True)

    async def steps(app, _pilot):
        assert (app.phase, len(app.screen_stack)) == (shell.RUN, 1)

    drive(steps, tapes, no_pause=True)


def test_a_run_that_cannot_be_made_leaves_the_files_waiting(tapes):
    def no_room(_files):
        raise OSError("no space left")

    async def steps(app, _pilot):
        assert (app.phase, len(app.queue.having("queued")), "no space left" in app.said) == (shell.QUEUE, 2, True)

    drive(steps, tapes, run_class=no_room)


@pytest.mark.parametrize(("retried", "status"), [("failed", 75), ("done", 0)])
def test_a_file_lost_for_want_of_memory_keeps_its_exit_status(tapes, retried, status):
    async def steps(app, pilot):
        app.run_child.states("failed")
        app.run_child.code = 75
        await turn(app, pilot)
        assert app._status() == 75
        app._retry()
        app.run_child.states(retried)
        app.run_child.code = status
        await turn(app, pilot)
        assert app._status() == status

    drive(steps, tapes[:1])


def test_a_removed_file_leaves_no_exit_status_and_is_not_restored_again(tapes):
    async def steps(app, pilot):
        app.run_child.states("failed", "failed")
        app.run_child.code = 75
        await turn(app, pilot)
        app.queue.remove(tapes[0])
        assert app._status() == 75
        app.codes[tapes[1]] = 1
        assert app._status() == 1
        app.queue.remove(tapes[1])
        assert (app.unfinished(), app.took_paths) == ([], True)

    drive(steps, tapes)


@pytest.mark.parametrize(("code", "state"), [(0, "done"), (1, "failed"), (2, "failed")])
def test_the_exit_code_settles_what_the_last_report_left_open(tapes, code, state):
    async def steps(app, pilot):
        app.run_child.states("running", "queued")
        app.run_child.code = code
        for entry in app.queue.entries.values():
            entry.output.write_bytes(b"restored")
        await turn(app, pilot)
        assert ([entry.state for entry in app.queue.entries.values()], app._status()) == ([state] * 2, code)

    drive(steps, tapes)


def test_a_file_moved_away_before_its_turn_is_not_called_restored(tapes):
    async def steps(app, pilot):
        app.run_child.files = tapes[:1]
        app.run_child.states("done")
        app.run_child.code = 0
        await turn(app, pilot)
        assert [entry.state for entry in app.queue.entries.values()] == ["done", "failed"]
        assert (app.notes, app._status()) == ({tapes[1]: running.NO_COPY}, running.EXIT_FAILED)

    drive(steps, tapes)


def test_a_later_failure_without_a_reason_drops_the_earlier_one(tapes):
    async def steps(app, pilot):
        for reason in ("The disk is full", ""):
            app.run_child.said = {"files": [{"path": str(tapes[0]), "state": "failed", "error": reason}]}
            app.tick()
            await pilot.pause()
            assert app.notes[tapes[0]] == reason

    drive(steps, tapes)


def test_a_timer_that_ends_while_the_interface_closes_finds_nothing_to_do(tapes, monkeypatch):
    monkeypatch.setattr(tui.Burst, "dropped", lambda _self: True)

    async def steps(app, _pilot):
        app.outcome = 1
        for card in (tui.PathInput, running.RunCard, running.LogCard):
            await app.query(card).remove()
        app.run_child.lines, app.run_child.code = ["a line"], 0
        app.tick()
        app._after_quiet(app._typing_paused)
        assert app.phase == shell.RUN

    drive(steps, tapes)
