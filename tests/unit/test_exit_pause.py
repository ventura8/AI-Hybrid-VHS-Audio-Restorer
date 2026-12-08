"""The end-of-run pause waits only for a person at a visible console (`modules/exit_pause.py`).

Reproduced 2026-12-08: a restore started with `Start-Process -WindowStyle Hidden` inherited a hidden console whose
stdin passed GetConsoleMode, and sat at "Press Enter to exit..." for an hour after its batch finished.
"""

import ctypes
import subprocess
import sys
import types
from pathlib import Path

import pytest

import restore_audio_hybrid
from modules import exit_pause
from modules.memory_guard import BATCH_CHILD_ENV

REPO_ROOT = Path(__file__).resolve().parents[2]


def _all_present(monkeypatch, visible=True):
    monkeypatch.setattr(exit_pause, "stdin_is_console", lambda: True)
    monkeypatch.setattr(exit_pause, "_stdout_is_terminal", lambda: True)
    monkeypatch.setattr(exit_pause, "console_window_visible", lambda: visible)


def test_strip_flag_removes_only_no_pause():
    assert exit_pause.strip_flag(["app.py", "--no-pause", "a.mp4"]) == (["app.py", "a.mp4"], True)
    assert exit_pause.strip_flag(["app.py", "a.mp4"]) == (["app.py", "a.mp4"], False)


def test_a_person_at_a_visible_console_gets_the_pause(monkeypatch):
    _all_present(monkeypatch)
    assert exit_pause.should_pause(environ={}) is True


def test_a_hidden_console_never_pauses(monkeypatch):
    _all_present(monkeypatch, visible=False)
    assert exit_pause.should_pause(environ={}) is False


def test_the_flag_turns_the_pause_off(monkeypatch):
    _all_present(monkeypatch)
    assert exit_pause.should_pause(no_pause_flag=True, environ={}) is False


@pytest.mark.parametrize(
    ("environ", "expected"), [({"AI_RESTORE_NO_PAUSE": "1"}, False), ({"AI_RESTORE_NO_PAUSE": "0"}, True), ({BATCH_CHILD_ENV: "1"}, False)]
)
def test_the_environment_turns_the_pause_off(monkeypatch, environ, expected):
    _all_present(monkeypatch)
    assert exit_pause.should_pause(environ=environ) is expected


def test_the_default_environment_is_the_process_one(monkeypatch):
    _all_present(monkeypatch)
    monkeypatch.setenv("AI_RESTORE_NO_PAUSE", "yes")
    assert exit_pause.should_pause() is False


def test_stdout_to_a_file_never_pauses(monkeypatch):
    monkeypatch.setattr(exit_pause, "stdin_is_console", lambda: True)
    monkeypatch.setattr(exit_pause, "console_window_visible", lambda: True)
    monkeypatch.setattr(exit_pause, "_is_terminal", lambda _stream: False)
    assert exit_pause.should_pause(environ={}) is False


@pytest.mark.parametrize("stdout", [None, types.SimpleNamespace()])
def test_a_missing_stdout_is_no_terminal(monkeypatch, stdout):
    monkeypatch.setattr(exit_pause.sys, "stdout", stdout)
    assert exit_pause._stdout_is_terminal() is False


def test_off_windows_the_window_check_passes(monkeypatch):
    monkeypatch.setattr(exit_pause.sys, "platform", "linux")
    assert exit_pause.console_window_visible() is True


@pytest.mark.parametrize(
    ("hwnd", "owner", "visible", "expected"),
    [(0, 0, set(), False), (5, 0, set(), False), (5, 0, {5}, True), (5, 9, {9}, True), (5, 9, set(), False)],
)
def test_the_window_check_reads_the_console_window_and_its_owner(monkeypatch, hwnd, owner, visible, expected):
    monkeypatch.setattr(exit_pause.sys, "platform", "win32")
    user32 = types.SimpleNamespace(GetWindow=lambda _h, _kind: owner, IsWindowVisible=lambda h: h in visible)
    kernel32 = types.SimpleNamespace(GetConsoleWindow=lambda: hwnd)
    monkeypatch.setattr(ctypes, "windll", types.SimpleNamespace(kernel32=kernel32, user32=user32), raising=False)
    assert exit_pause.console_window_visible() is expected


def test_a_failing_window_check_does_not_pause(monkeypatch):
    """No user32 (or a call that raises) reads as nobody watching, never as a crash at exit."""
    monkeypatch.setattr(exit_pause.sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", types.SimpleNamespace(), raising=False)
    assert exit_pause.console_window_visible() is False


@pytest.mark.skipif(sys.platform != "win32", reason="a hidden conhost is Windows'")
def test_a_real_hidden_console_does_not_pause(tmp_path):
    """The 2026-12-08 launch: a fresh, hidden console inherited on stdin and stdout."""
    out = tmp_path / "verdict.txt"
    verdict = "f'{ui.stdin_is_console()} {exit_pause.should_pause(environ={})}'"
    code = f"from modules import exit_pause, ui; open({str(out)!r}, 'w').write({verdict})"
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = 0
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        creationflags=subprocess.CREATE_NEW_CONSOLE,
        startupinfo=startup,
        timeout=120,
        check=True,
    )
    assert out.read_text(encoding="utf-8") == "True False"


@pytest.mark.parametrize("value", ["", "false", "no", "off", " Off "])
def test_an_off_value_allows_the_pause(monkeypatch, value):
    """Every value modules/exit_pause.py reads as off leaves the pause allowed."""
    _all_present(monkeypatch)
    assert exit_pause.should_pause(environ={"AI_RESTORE_NO_PAUSE": value}) is True


def test_start_bat_keeps_the_app_exit_code():
    """start.bat pauses, then exits with python's own status."""
    text = (REPO_ROOT / "install_dependencies.ps1").read_text(encoding="utf-8-sig")
    tail = text.split("--no-pause %*", 1)[1]
    lines = [line.strip() for line in tail.splitlines()]
    assert lines[1:4] == ["set RC=%ERRORLEVEL%", "pause", "exit /b %RC%"]


def test_main_strips_the_flag_before_reading_inputs(monkeypatch):
    """main() drops --no-pause from sys.argv before the inputs are read and passes it to should_pause."""
    seen = {}

    def fake_inputs():
        seen["argv"] = list(sys.argv)
        return ["a.mp4"], None

    def fake_should_pause(no_pause_flag=False, **_kwargs):
        seen["no_pause"] = no_pause_flag
        return False

    monkeypatch.setattr(sys, "argv", ["restore_audio_hybrid.py", "--no-pause", "a.mp4"])
    monkeypatch.setattr(restore_audio_hybrid.batch_parent, "start_watchdog", lambda _stop: None)
    monkeypatch.setattr(restore_audio_hybrid, "select_ear_listener", lambda: None)
    monkeypatch.setattr(restore_audio_hybrid, "run_init_sequence", lambda: (None, "gpu"))
    monkeypatch.setattr(restore_audio_hybrid, "_dependency_failure", lambda: None)
    monkeypatch.setattr(restore_audio_hybrid, "_show_banner", lambda: None)
    monkeypatch.setattr(restore_audio_hybrid, "_get_input_files", fake_inputs)
    monkeypatch.setattr(restore_audio_hybrid, "_process_files", lambda files, gpu: [])
    monkeypatch.setattr(restore_audio_hybrid.exit_pause, "should_pause", fake_should_pause)
    restore_audio_hybrid.main()
    assert seen == {"argv": ["restore_audio_hybrid.py", "a.mp4"], "no_pause": True}
