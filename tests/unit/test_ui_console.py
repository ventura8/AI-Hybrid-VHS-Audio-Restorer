"""Console detection, stdin fallbacks and the scan error paths of modules.ui."""

import io
import sys
from unittest.mock import MagicMock, patch

import pytest

import modules.ui


class _TtyStream:
    def __init__(self, tty):
        self._tty = tty

    def isatty(self):
        return self._tty

    def fileno(self):
        return 0


def test_is_terminal_is_false_for_a_stream_that_is_not_a_tty():
    assert modules.ui._is_terminal(_TtyStream(False)) is False


@pytest.mark.parametrize(("platform_name", "console", "expected"), [("win32", False, False), ("win32", True, True), ("linux", False, True)])
def test_is_terminal_asks_the_windows_console_only_on_win32(platform_name, console, expected):
    with patch.object(modules.ui.sys, "platform", platform_name), patch.object(modules.ui, "_windows_console", return_value=console):
        assert modules.ui._is_terminal(_TtyStream(True)) is expected


def test_windows_console_reads_the_console_mode_of_the_handle():
    kernel32 = MagicMock()
    kernel32.GetConsoleMode.return_value = 1
    msvcrt = MagicMock()
    msvcrt.get_osfhandle.return_value = 7
    fake_ctypes = MagicMock()
    fake_ctypes.windll.kernel32 = kernel32
    with patch.dict(sys.modules, {"ctypes": fake_ctypes}), patch.object(modules.ui.importlib, "import_module", return_value=msvcrt):
        assert modules.ui._windows_console(3) is True
    msvcrt.get_osfhandle.assert_called_once_with(3)


@pytest.mark.parametrize("stdin", [None, io.StringIO("")])
def test_stdin_is_console_is_false_for_a_missing_or_piped_stdin(stdin):
    with patch.object(modules.ui.sys, "stdin", stdin):
        assert modules.ui.stdin_is_console() is False


def test_stdin_is_console_is_false_for_a_closed_stdin():
    closed = io.StringIO("")
    closed.close()
    with patch.object(modules.ui.sys, "stdin", closed):
        assert modules.ui.stdin_is_console() is False


def test_get_input_files_asks_nothing_without_a_console(capsys):
    with patch("sys.argv", ["script.py"]), patch.object(modules.ui, "stdin_is_console", return_value=False):
        assert modules.ui._get_input_files() == ([], False)
    assert "stdin is not a terminal" in capsys.readouterr().out


def test_scan_directory_reports_a_folder_it_cannot_read(tmp_path, capsys):
    with patch.object(modules.ui, "_scan_directory_files", side_effect=OSError):
        assert modules.ui._scan_directory(tmp_path) == []
    assert "Could not access folder" in capsys.readouterr().out


def test_scan_default_input_dir_stops_when_the_input_folder_cannot_be_made(capsys):
    folder = MagicMock()
    folder.mkdir.side_effect = OSError
    with patch.object(modules.ui, "INPUT_DIR", folder):
        assert modules.ui._scan_default_input_dir() == ([], False)
    assert "Could not create or access 'input' folder" in capsys.readouterr().out


def test_clean_user_input_strips_single_quotes():
    assert modules.ui._clean_user_input("'C:/tape.mp4'") == "C:/tape.mp4"
