"""The settings screen (modules/tui/settings.py)."""

import asyncio
from pathlib import Path

import pytest
from textual.widgets import Input, OptionList, Static

from modules import config
from modules.config_edit import ConfigFile, Setting
from modules.tui import app as tui
from modules.tui import settings, shell, theme
from tests.unit.tui_pilot import PatientPilot

SHIPPED = Path(__file__).resolve().parents[2] / "config.yaml"


@pytest.fixture(name="file")
def _file(tmp_path, monkeypatch):
    target = tmp_path / "config.yaml"
    target.write_bytes(SHIPPED.read_bytes())
    monkeypatch.setattr(tui, "config_to_edit", lambda: target)
    monkeypatch.setattr(theme.os_accent, "read", lambda: (None, None))
    return target


def drive(steps):
    """Runs `steps(app, pilot)` with the settings open."""

    async def session():
        app = tui.RestorerApp()
        async with app.run_test(size=(110, 34)) as pilot:
            patient = PatientPilot(app, pilot)
            await patient.press("f2")
            await steps(app, patient)

    asyncio.run(session())


def _values(file):
    return ConfigFile(file).settings


def _said(app):
    return str(app.screen.query_one("#said", Static).content)


def test_the_engine_is_picked_and_shown_and_names_the_output(file):
    async def steps(app, pilot):
        assert [setting.key for setting in app.screen.shown] == list(settings.EVERYDAY)
        await pilot.press("enter")
        await pilot.press("down", "down", "enter")
        assert "Engine is now cathar" in _said(app)
        await pilot.press("escape")
        assert (app.engine, str(app.query_one("#engine", Static).content)) == ("cathar", "Engine: cathar")

    drive(steps)
    assert _values(file)["process_mode"] == "cathar"


def test_a_switch_turns_over_and_back(file):
    async def steps(app, pilot):
        await pilot.press("down", "enter")
        assert _values(file)["two_pass_enable"] is False
        assert app.screen.query_one("#settings", OptionList).highlighted == 1
        await pilot.press("enter")
        await pilot.click("#close")

    drive(steps)
    assert file.read_bytes() == SHIPPED.read_bytes()


def test_any_setting_is_found_by_name_and_a_wrong_value_is_refused(file):
    async def steps(app, pilot):
        app.screen.query_one("#search").focus()
        await pilot.press(*"enhance tau", "enter")
        assert [setting.key for setting in app.screen.shown] == ["enhance_tau"]
        assert "Temperature" in str(app.screen.query_one("#about", Static).content)
        await pilot.press("enter")
        app.screen.query_one(Input).value = "loud"
        await pilot.press("enter")
        assert "Invalid enhance_tau='loud'" in _said(app)
        await pilot.press("enter")
        app.screen.query_one(Input).value = "0.5"
        await pilot.press("enter")
        await pilot.press("enter", "escape")
        app.screen.query_one("#search", Input).value = "no such thing"
        await pilot.pause()
        assert app.screen.shown == []
        await pilot.press("down")

    drive(steps)
    assert _values(file)["enhance_tau"] == 0.5


def test_leaving_a_pick_changes_nothing(file):
    async def steps(_app, pilot):
        await pilot.press("enter", "escape", "escape")

    drive(steps)
    assert file.read_bytes() == SHIPPED.read_bytes()


def test_a_file_that_cannot_be_read_says_so(file):
    file.write_text("- nothing\n", encoding="utf-8")

    async def steps(app, _pilot):
        assert "not a valid settings file" in app.said
        assert len(app.screen_stack) == 1
        app.phase = shell.RUN
        allowed = app.check_action("settings", ())
        app.phase = shell.QUEUE
        assert allowed is False

    drive(steps)


def test_every_engine_offered_is_one_the_app_has():
    assert set(settings.ENGINES) <= config.VALID_PROCESS_MODES
    assert set(settings.EVERYDAY) <= set(config.CONFIG)


def test_the_words_for_values():
    assert settings.value_text(Setting("a", "")) == "(empty)"
    assert settings.options_of(Setting("sync_method", "shift")) == {"shift": "shift", "dtw": "dtw"}
    assert settings.options_of(Setting("enable_adeclick", True)) == settings.ON_OFF
