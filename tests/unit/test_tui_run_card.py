"""The card of a run: small, expanded, and what it says (modules/tui/run_card.py)."""

import asyncio
from unittest.mock import Mock

import pytest
from textual.widgets import Static

from modules import run_phases, run_report, run_status
from modules.tui import app as tui
from modules.tui import log_card, run_card, shell, theme, wording
from tests.unit.tui_pilot import PatientPilot

STEPS = [
    {"text": "Analysing the tape", "state": "done", "took_s": 102.0, "left_s": 0.0},
    {"text": "Restoring the whole tape", "state": "running", "took_s": 60.0, "left_s": 90.0},
    {"text": "Comparing the versions", "state": "waiting", "took_s": 0.0, "left_s": 300.0},
]
FILE = {"length_s": 1200.0, "elapsed_s": 150.0, "left_s": 450.0, "steps": STEPS}
REPORT = {"fraction": 0.25, "elapsed_s": 150.0, "left_s": 450.0, "activity": "Restoring", "file": FILE}


def _text(app, name):
    return str(app.query_one(name, Static).content)


def drive(steps, monkeypatch, size=(120, 30)):
    """Runs `steps(app, pilot, card)` on a screen that shows a run."""
    monkeypatch.setattr(theme.os_accent, "read", lambda: (None, None))

    async def session():
        app = tui.RestorerApp()
        async with app.run_test(size=size) as pilot:
            app.phase = shell.RUN
            app.run_child = Mock(stop_asked=None, **{"exit_code.return_value": None, "drain.return_value": [], "report.return_value": {}})
            app._refresh_all()
            card = app.query_one(run_card.RunCard)
            card.begin("auto")
            card.show(REPORT, "Restoring\nFile 1 of 1: tape.mp4")
            await pilot.pause()
            await steps(app, PatientPilot(app, pilot), card)
            app.phase = shell.QUEUE

    asyncio.run(session())


def _starts(app):
    """The first step's name and every fact, as the card shows them."""
    return {_text(app, "#steps")[:22], *_text(app, "#facts").splitlines()}


def test_it_opens_small_and_expands_with_a_key_and_a_click(monkeypatch):
    async def steps(app, pilot, card):
        assert (app.query_one("#details").display, _text(app, "#more")) == (False, "[+] Show details (F3)")
        small = card.size.height
        await pilot.press("f3")
        await pilot.pause()
        assert card.size.height > small
        assert {"[x] Analysing the tape", "Speed        2.0 times playing speed"} <= _starts(app)
        await pilot.click("#more")
        assert not card.expanded

    drive(steps, monkeypatch)


def test_the_log_and_the_details_take_turns(monkeypatch):
    async def steps(app, pilot, card):
        await pilot.press("f3", "ctrl+l")
        assert (card.expanded, app.query_one("#log").display) == (False, True)
        await pilot.press("f3")
        assert (card.expanded, app.query_one("#log").display) == (True, False)

    drive(steps, monkeypatch, size=(80, 24))


def test_the_log_card_shows_the_newest_line_and_opens_on_a_click(monkeypatch):
    async def steps(app, pilot, _card):
        log = app.query_one(log_card.LogCard)
        app._take_lines(["one line", "the newest line", "  "])
        assert (_text(app, "#log-more"), _text(app, "#latest")) == ("[+] Show log (Ctrl+L)", "the newest line")
        await pilot.click("#log-more")
        await pilot.pause()
        assert (log.expanded, len(app.query_one("#log").lines)) == (True, 3)
        await pilot.click("#log")
        assert (log.expanded, _text(app, "#log-more"), _text(app, "#latest")) == (True, "[-] Hide log (Ctrl+L)", "")
        await pilot.press("ctrl+l")
        assert (log.expanded, _text(app, "#latest")) == (False, "the newest line")

    drive(steps, monkeypatch)


def test_before_a_run_there_is_no_log_card(monkeypatch):
    async def steps(app, pilot, _card):
        app.phase = shell.QUEUE
        app._refresh_all()
        await pilot.pause()
        assert (app.query_one(log_card.LogCard).display, app.check_action("log", ())) == (False, False)

    drive(steps, monkeypatch)


def test_the_engine_auto_chose(monkeypatch):
    async def steps(app, _pilot, card):
        card.note("  [AI Auto-Decision] Target Mode: 'cathar'")
        card.expand(True)
        assert "cathar (auto)" in _text(app, "#facts")
        card.begin("cathar")
        card.note("  [AI Auto-Decision] Target Mode: 'cathar'")
        assert card.engine == "cathar"

    drive(steps, monkeypatch)


@pytest.mark.parametrize(("step", "ending"), [(STEPS[0], "0:01:42"), (STEPS[1], "0:01:00, 0:01:30 left"), (STEPS[2], "about 0:05:00")])
def test_a_step_says_its_time(step, ending):
    assert run_card.step_line(step).endswith(ending)


def test_facts_that_are_not_known_are_left_out():
    unknown = run_card.file_facts({**FILE, "length_s": None, "elapsed_s": 0.0, "left_s": 0.0})
    assert run_card.facts_text(unknown).splitlines() == ["This file    0%, about 0:00:00 left"]
    assert run_card.file_facts(None) == {}
    assert run_card.speed_text(10.0, 0.0) == ""
    assert wording.time_text(None) == ""


def test_the_overview_of_a_file_names_its_steps():
    now = [0.0]
    phases = run_phases.Phases(100.0, run_phases.TWO_PASS, clock=lambda: now[0])
    now[0] = 2.0
    phases.begin("pass 1")
    phases.end("pass 1")
    phases.begin("group incumbent gate")
    rows = {name: state for name, state, _took, _left in phases.overview()}
    waiting = dict.fromkeys(("cluster gates", "stitch", "sync and mux"), "waiting")
    assert rows == {"prepare": "done", "pass 1": "done", "group incumbent gate": "running", **waiting}


@pytest.fixture(name="report")
def _report(monkeypatch, tmp_path):
    """A run of two files under way, the first at its first step; reads its report."""
    monkeypatch.setattr(run_status, "_RUN", None)
    monkeypatch.setattr(run_report, "WRITE_EVERY_S", 0.0)
    target = tmp_path / "report.json"
    run_report.begin(["a.mp4", "b.mp4"], {run_report.REPORT_ENV: str(target)})
    run_report.lengths({"a.mp4": 120.0, "b.mp4": 1.0})
    run_status.begin([120.0, None])
    run_report.file_state("a.mp4", run_report.RUNNING)
    run_status.begin_file(0)
    run_status.note_log("  [Step 1/4] Reading the tape...")
    yield lambda: run_report.read(target)
    run_report.begin([], {})


def test_the_report_carries_the_file_under_way(report):
    file = report()["file"]
    assert file["length_s"] == 120.0
    assert [step["text"] for step in file["steps"]] == ["Preparing", "Reading the tape", "Step 2", "Syncing", "Writing the video"]


def test_a_finished_file_has_its_times(report):
    run_report.result("a.mp4", True)
    run_status.end_file()
    data = report()
    assert data["file"] is None
    assert [item["length_s"] for item in data["files"]] == [120.0, None]
    assert data["files"][0]["took_s"] >= 0.0


def test_lengths_without_a_report_are_dropped():
    run_report.begin([], {})
    run_report.lengths({"a.mp4": 5.0})
    assert not run_report.reporting()


def test_every_file_has_its_own_engine_and_files_side_by_side_no_steps(monkeypatch):
    async def steps(app, _pilot, card):
        for engine in ("cathar", "auto_pure_linear"):
            card.note(f"  [AI Auto-Decision] Target Mode: '{engine}'")
        assert card.engine == "auto_pure_linear (auto)"
        card.show({**REPORT, "file": {}}, "1 of 3 files finished")
        card.expand(True)
        assert _text(app, "#steps") == run_card.SIDE_BY_SIDE

    drive(steps, monkeypatch)
