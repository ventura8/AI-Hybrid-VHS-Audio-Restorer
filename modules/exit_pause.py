"""Whether the app may wait for Enter before it exits.

A run launched by an agent or a script with no person at it must never wait. `stdin_is_console` alone let one
through on 2026-12-08: a restore started detached with `Start-Process -WindowStyle Hidden` (no stdin redirect)
inherits a real but hidden console, whose stdin passes GetConsoleMode, and sat at "Press Enter to exit..." for an
hour after its batch finished. So the pause also needs stdout at a terminal and, on Windows, a console window a
person can see; `--no-pause` or `AI_RESTORE_NO_PAUSE=1` turn it off outright, and a batch child never pauses.
"""

import ctypes
import os
import sys

from .console_check import is_terminal, stdin_is_console
from .memory_guard import BATCH_CHILD_ENV

NO_PAUSE_FLAG = "--no-pause"
NO_PAUSE_ENV = "AI_RESTORE_NO_PAUSE"
_GW_OWNER = 4
_OFF_VALUES = ("", "0", "false", "no", "off")


def strip_flag(argv):
    """`argv` without `--no-pause`, and whether it was there."""
    kept = [arg for arg in argv if arg != NO_PAUSE_FLAG]
    return kept, len(kept) != len(argv)


def _env_forbids(environ):
    """True when the environment asks for no pause, or names this process a batch child."""
    return bool(environ.get(BATCH_CHILD_ENV)) or asked_by(environ)


def asked_by(environ):
    """True when `AI_RESTORE_NO_PAUSE` asks for what `--no-pause` does."""
    return environ.get(NO_PAUSE_ENV, "").strip().lower() not in _OFF_VALUES


def _stdout_is_terminal():
    """True when stdout is an open terminal (a file or a pipe means nobody reads the prompt)."""
    try:
        return sys.stdout is not None and is_terminal(sys.stdout)
    except (AttributeError, ValueError, OSError):
        return False


def console_window_visible():
    """True when this process's console has a window a person can see.

    A hidden conhost (Start-Process -WindowStyle Hidden, CREATE_NO_WINDOW) reads False. Under a pseudo console
    (Windows Terminal) the console's window is a hidden stand-in owned by the terminal's window, so the owner counts.
    Off Windows a terminal on stdin and stdout is enough.
    """
    if sys.platform != "win32":
        return True
    try:
        return _win_console_visible()
    except (AttributeError, OSError):
        return False


def _win_console_visible():
    """GetConsoleWindow, then its own or its owner's visibility; HWNDs typed as pointers so none is truncated."""
    hwnd_t = ctypes.c_void_p
    kernel32, user32 = ctypes.windll.kernel32, ctypes.windll.user32
    kernel32.GetConsoleWindow.restype = hwnd_t
    user32.GetWindow.argtypes = (hwnd_t, ctypes.c_uint)
    user32.GetWindow.restype = hwnd_t
    user32.IsWindowVisible.argtypes = (hwnd_t,)
    hwnd = kernel32.GetConsoleWindow()
    if not hwnd:
        return False
    owner = user32.GetWindow(hwnd, _GW_OWNER)
    return bool(user32.IsWindowVisible(hwnd) or (owner and user32.IsWindowVisible(owner)))


def should_pause(no_pause_flag=False, environ=None):
    """True only when a person can see the console and answer the prompt."""
    environ = os.environ if environ is None else environ
    if no_pause_flag or _env_forbids(environ):
        return False
    return person_present()


def person_present():
    """True when stdin and stdout are terminals and the console's window can be seen."""
    return all(check() for check in (stdin_is_console, _stdout_is_terminal, console_window_visible))
