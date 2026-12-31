"""Whether a stream is a terminal a person sits at. Imports nothing heavy: the launcher asks before torch is loaded."""

import importlib
import sys


def windows_console(fd):
    """True when the Windows handle behind `fd` is a console: GetConsoleMode succeeds on nothing else.

    `msvcrt` exists on Windows only, so it is imported by name here: a static import fails the
    Linux CI's pylint (E0401) though this function only runs on win32.
    """
    import ctypes

    msvcrt = importlib.import_module("msvcrt")
    mode = ctypes.c_uint32()
    return bool(ctypes.windll.kernel32.GetConsoleMode(msvcrt.get_osfhandle(fd), ctypes.byref(mode)))


def is_terminal(stream):
    """isatty, made strict on Windows, where the NUL device a detached stdin opens also reports a tty."""
    if not stream.isatty():
        return False
    return windows_console(stream.fileno()) if sys.platform == "win32" else True


def stdin_is_console():
    """True when a person can answer a prompt: stdin is an open terminal.

    A batch launched with stdin detached (DEVNULL), piped or closed gets False, so no prompt
    waits on it; a closed stream raises ValueError on isatty and counts as no console.
    """
    try:
        return sys.stdin is not None and is_terminal(sys.stdin)
    except (AttributeError, ValueError, OSError):
        return False
