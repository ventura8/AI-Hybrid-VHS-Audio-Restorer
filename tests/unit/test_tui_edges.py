"""The text interface where two things happen at once, or nobody is there (modules/tui/app.py, running.py)."""

import pytest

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
