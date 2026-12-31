"""Opens the text interface where it can run, and says what the plain console has to do where it cannot."""

import os
from dataclasses import dataclass
from pathlib import Path

from modules import exit_pause, file_list

from . import gate

# start.bat keeps the window open after the app; it leaves that out when this file exists: the person closed the
# interface themselves.
CLOSED_ENV = "AI_RESTORE_CLOSED_FILE"
EXIT_NOTHING_RAN = 2


@dataclass
class PlainConsole:
    """The plain console takes over, with these arguments."""

    argv: list
    # In a new interpreter: this one read the settings when it started, and F2 may have changed them since.
    fresh: bool = False


def _without_switches(argv):
    return [arg for arg in argv if arg != gate.NO_TUI_FLAG]


def run(argv, environ=None):
    """The exit status of a run in the interface, or a `PlainConsole`."""
    environ = os.environ if environ is None else environ
    if gate.silent_no(argv, environ):
        return PlainConsole(_without_switches(argv))
    reason = gate.obstacle(environ)
    if reason:
        print(f">> Plain console: {reason}.")
        return PlainConsole(argv)
    return _open(argv, environ)


def _open(argv, environ):
    try:
        argv = file_list.expand(argv)
    except (OSError, ValueError):
        return PlainConsole(argv)  # which says what is wrong with the list
    try:
        from .app import RestorerApp
    except Exception as exc:
        print(f">> Plain console: the text interface could not be loaded ({exc}).")
        return PlainConsole(argv)
    return _show(RestorerApp, argv, environ)


def _show(app_class, argv, environ):
    paths, flagged = exit_pause.strip_flag(argv)
    no_pause = flagged or exit_pause.asked_by(environ)
    launcher_waits = bool(environ.get(CLOSED_ENV))
    app = app_class(list(map(Path, paths)), close_when_done=no_pause and not launcher_waits)
    try:
        app.run()
    except Exception as exc:
        print(f">> The text interface stopped: {type(exc).__name__}: {exc}")
    finally:
        app.shut_down()
    if app.outcome is None:
        return _take_over(app, paths, no_pause)
    _say_goodbye(app, environ)
    return app.outcome


def _take_over(app, paths, no_pause):
    """The interface broke down: the plain console goes on with the files that are not restored yet, if any."""
    print(">> The text interface stopped working. Going on in the plain console (AI_RESTORE_TUI=0 always uses it).")
    # An empty list of files: it broke down before it took them.
    left = list(map(str, app.unfinished())) if len(app.queue) else paths
    if len(app.queue) > len(left) == 0:
        return 0
    return PlainConsole([*left, *([exit_pause.NO_PAUSE_FLAG] if no_pause else [])], fresh=True)


def _say_goodbye(app, environ):
    """What was done, left in the terminal after the interface is gone."""
    _say_results(app)
    marker = environ.get(CLOSED_ENV)
    if marker:
        _leave(Path(marker))


def _say_nothing_ran(app):
    if app.outcome == EXIT_NOTHING_RAN and app.said:
        print(app.said)


def _say_results(app):
    if app.phase == "queue" or not len(app.queue):
        _say_nothing_ran(app)
        return
    print(app.summary().replace(" See the log (Ctrl+L) for the reason.", " The reasons are in session_log.txt."))
    print("".join(f"  {entry.output}\n" for entry in app.queue.having("done", "already")), end="")


def _leave(marker):
    try:
        marker.write_text("closed\n", encoding="utf-8")
    except OSError:
        return
