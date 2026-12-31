"""Terminal detection shared by the launcher, the prompt and the closing pause (modules/console_check.py)."""

import io
import sys
from unittest.mock import MagicMock, patch

import pytest

from modules import console_check


class _TtyStream:
    def __init__(self, tty):
        self._tty = tty

    def isatty(self):
        return self._tty

    def fileno(self):
        return 0


def test_a_stream_that_is_not_a_tty_is_no_terminal():
    assert console_check.is_terminal(_TtyStream(False)) is False


@pytest.mark.parametrize(("platform_name", "console", "expected"), [("win32", False, False), ("win32", True, True), ("linux", False, True)])
def test_the_windows_console_is_asked_only_on_win32(platform_name, console, expected):
    with patch.object(console_check.sys, "platform", platform_name), patch.object(console_check, "windows_console", return_value=console):
        assert console_check.is_terminal(_TtyStream(True)) is expected


def test_windows_console_reads_the_console_mode_of_the_handle():
    msvcrt, fake_ctypes = MagicMock(), MagicMock()
    fake_ctypes.windll.kernel32.GetConsoleMode.return_value = 1
    msvcrt.get_osfhandle.return_value = 7
    with patch.dict(sys.modules, {"ctypes": fake_ctypes}), patch.object(console_check.importlib, "import_module", return_value=msvcrt):
        assert console_check.windows_console(3) is True
    msvcrt.get_osfhandle.assert_called_once_with(3)


def test_a_missing_piped_or_closed_stdin_is_no_console():
    closed = io.StringIO("")
    closed.close()
    for stdin in (None, io.StringIO(""), closed):
        with patch.object(console_check.sys, "stdin", stdin):
            assert console_check.stdin_is_console() is False
