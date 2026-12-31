"""When the text interface opens, and how the plain console takes over (modules/tui/gate.py, launch.py)."""

import ctypes
import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import restore_audio_tui
from modules.tui import app as tui_app
from modules.tui import gate, launch


@pytest.fixture(name="person", autouse=True)
def _person(monkeypatch):
    """A person at a terminal of a usual size, no screen reader."""
    monkeypatch.setattr(gate.exit_pause, "person_present", lambda: True)
    monkeypatch.setattr(gate, "screen_reader_running", lambda: False)
    monkeypatch.setattr(gate.shutil, "get_terminal_size", lambda *_args, **_named: os.terminal_size((110, 34)))


@pytest.mark.parametrize(
    ("argv", "environ"), [(["--no-tui"], {}), (["-h"], {}), ([], {"AI_RESTORE_TUI": "0"}), ([], {gate.BATCH_CHILD_ENV: "1"})]
)
def test_it_stays_shut_without_a_word(argv, environ, capsys):
    outcome = launch.run([*argv, "a.mp4"], environ)
    assert "a.mp4" in outcome.argv
    assert "--no-tui" not in outcome.argv
    assert capsys.readouterr().out == ""


def test_nobody_at_the_terminal_gets_the_plain_console(monkeypatch):
    monkeypatch.setattr(gate.exit_pause, "person_present", lambda: False)
    assert launch.run(["a.mp4"], {}) == launch.PlainConsole(["a.mp4"])


def test_a_dumb_or_small_terminal(monkeypatch):
    assert gate.obstacle({}) is None
    assert "TERM=dumb" in gate.obstacle({"TERM": "dumb"})
    monkeypatch.setattr(gate.shutil, "get_terminal_size", lambda *_args, **_named: os.terminal_size((40, 10)))
    assert "40x10" in gate.obstacle({})
    assert gate.obstacle({"AI_RESTORE_TUI": "1"}) is None


def test_a_screen_reader(monkeypatch):
    monkeypatch.setattr(gate, "screen_reader_running", lambda: True)
    assert "screen reader" in gate.obstacle({})


def test_without_textual_the_reason_is_printed(monkeypatch, capsys):
    monkeypatch.setattr(gate.importlib.util, "find_spec", lambda _name: None)
    assert launch.run(["a.mp4"], {}) == launch.PlainConsole(["a.mp4"])
    assert "Textual is not installed" in capsys.readouterr().out


def _screen_reader_answer(monkeypatch, windll):
    monkeypatch.undo()
    monkeypatch.setattr(gate.sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", windll, raising=False)
    return gate.screen_reader_running()


def test_the_screen_reader_question(monkeypatch):
    def says_yes(_what, _size, flag, _update):
        flag._obj.value = 1
        return 1

    assert _screen_reader_answer(monkeypatch, SimpleNamespace(user32=SimpleNamespace(SystemParametersInfoW=says_yes))) is True
    assert _screen_reader_answer(monkeypatch, SimpleNamespace()) is False
    monkeypatch.setattr(gate.sys, "platform", "linux")
    assert gate.screen_reader_running() is False


class _App:
    """Stands in for the interface: ends as `ending` says."""

    ending = 0

    def __init__(self, paths, close_when_done, no_pause):
        self.paths, self.close_when_done, self.closed = paths, close_when_done, False
        self.no_pause, self.took_paths = no_pause, False
        self.outcome, self.phase, self.queue = None, "results", self
        type(self).last = self

    def __len__(self):
        return 1

    def run(self):
        if isinstance(self.ending, Exception):
            raise self.ending
        self.outcome = self.ending

    def shut_down(self):
        self.closed = True

    def unfinished(self):
        return self.paths

    def summary(self):
        return "Finished: 1 restored."

    def having(self, *_states):
        return [SimpleNamespace(output="a_Cleaned.mp4")]


@pytest.fixture(name="fake")
def _fake(monkeypatch):
    monkeypatch.setattr(tui_app, "RestorerApp", _App)
    monkeypatch.setattr(_App, "ending", 0)
    return _App


def test_a_finished_run_leaves_its_summary_and_the_mark_for_start_bat(fake, tmp_path, capsys):
    marker = tmp_path / "closed.txt"
    assert launch.run(["--no-pause", "a.mp4"], {launch.CLOSED_ENV: str(marker)}) == 0
    assert (marker.exists(), fake.last.closed, fake.last.close_when_done) == (True, True, False)
    assert "a_Cleaned.mp4" in capsys.readouterr().out


def test_no_pause_closes_it_when_done_and_a_mark_that_cannot_be_left_is_no_error(fake, tmp_path):
    assert launch.run(["--no-pause", "a.mp4"], {}) == 0
    assert fake.last.close_when_done is True
    assert launch.run([], {launch.CLOSED_ENV: str(tmp_path / "no" / "folder")}) == 0


@pytest.mark.parametrize("ending", [None, RuntimeError("broken")])
def test_a_breakdown_hands_the_files_to_the_plain_console(fake, monkeypatch, ending, capsys):
    monkeypatch.setattr(fake, "ending", ending)
    assert launch.run(["--no-pause", "a.mp4"], {}) == launch.PlainConsole(["a.mp4", "--no-pause"], fresh=True)
    assert fake.last.closed
    assert "Going on in the plain console" in capsys.readouterr().out


def test_an_interface_that_does_not_load(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "modules.tui.app", None)
    assert launch.run(["a.mp4"], {}) == launch.PlainConsole(["a.mp4"])
    assert "could not be loaded" in capsys.readouterr().out


def test_the_entry_point(monkeypatch):
    import restore_audio_hybrid

    monkeypatch.setattr(launch, "run", lambda _argv: 1)
    assert restore_audio_tui.main() == 1
    seen = []
    monkeypatch.setattr(restore_audio_tui.sys, "argv", ["restore_audio_tui.py", "--no-tui", "a.mp4"])
    monkeypatch.setattr(launch, "run", lambda _argv: launch.PlainConsole(["a.mp4"]))
    monkeypatch.setattr(restore_audio_hybrid, "main", lambda: seen.append(list(restore_audio_tui.sys.argv)) or 2)
    assert restore_audio_tui.main() == 2
    assert seen == [["restore_audio_tui.py", "a.mp4"]]


def test_both_launchers_open_it():
    root = Path(__file__).resolve().parents[2]
    assert "restore_audio_tui.py" in (root / "start.sh").read_text(encoding="utf-8")
    installer = (root / "install_dependencies.ps1").read_text(encoding="utf-8")
    assert "restore_audio_tui.py" in installer
    assert launch.CLOSED_ENV in installer


def test_the_file_run_as_a_program_exits_with_the_status(monkeypatch):
    monkeypatch.setattr(launch, "run", lambda _argv: 3)
    with pytest.raises(SystemExit) as stop:
        runpy.run_path(restore_audio_tui.__file__, run_name="__main__")
    assert stop.value.code == 3


def test_the_environment_asks_for_no_pause_too(fake):
    launch.run(["a.mp4"], {"AI_RESTORE_NO_PAUSE": "1"})
    assert fake.last.close_when_done is True


def test_a_list_of_files_is_read_here_and_a_bad_one_left_to_the_console(fake, tmp_path):
    listed = tmp_path / "files.txt"
    listed.write_text("a.mp4\nb.mp4\n", encoding="utf-8")
    launch.run(["--files-from", str(listed)], {})
    assert fake.last.paths == [Path("a.mp4"), Path("b.mp4")]
    missing = ["--files-from", str(tmp_path / "none.txt")]
    assert launch.run(missing, {}) == launch.PlainConsole(missing)


def test_after_a_breakdown_the_console_is_a_new_interpreter(monkeypatch):
    waits = [KeyboardInterrupt(), 1]

    def wait():
        given = waits.pop(0)
        if isinstance(given, KeyboardInterrupt):
            raise given
        return given

    started = []

    def start(command):
        started.extend([command[:-1], restore_audio_tui.file_list.read(command[-1])])
        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(restore_audio_tui.subprocess, "Popen", start)
    monkeypatch.setattr(launch, "run", lambda _argv: launch.PlainConsole(["a.mp4", "--no-pause"], fresh=True))
    assert restore_audio_tui.main() == 1
    assert started == [[sys.executable, str(restore_audio_tui.CONSOLE), "--no-pause", "--files-from"], ["a.mp4"]]


def test_a_breakdown_with_every_file_restored_starts_nothing(fake, monkeypatch):
    monkeypatch.setattr(fake, "ending", None)
    monkeypatch.setattr(fake, "unfinished", lambda _self: [])
    monkeypatch.setattr(fake, "run", lambda self: setattr(self, "took_paths", True))
    assert launch.run(["a.mp4"], {}) == 0


def test_no_pause_reaches_the_interface_under_the_launcher_too(fake, tmp_path):
    launch.run(["--no-pause", "a.mp4"], {launch.CLOSED_ENV: str(tmp_path / "closed")})
    assert (fake.last.close_when_done, fake.last.no_pause) == (False, True)


def test_why_nothing_ran_is_left_in_the_terminal(fake, monkeypatch, capsys):
    monkeypatch.setattr(fake, "ending", launch.EXIT_NOTHING_RAN)
    monkeypatch.setattr(fake, "__len__", lambda _self: 0)
    monkeypatch.setattr(fake, "said", "Not found: a.mp4", raising=False)
    assert launch.run(["--no-pause", "a.mp4"], {}) == launch.EXIT_NOTHING_RAN
    assert capsys.readouterr().out == "Not found: a.mp4\n"
