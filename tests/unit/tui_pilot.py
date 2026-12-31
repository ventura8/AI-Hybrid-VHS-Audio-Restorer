"""A Textual pilot that waits for the screen, as a person does: on a busy machine a dialog takes a moment to draw.

With it, what the tests of the whole interface share: a run moved on by hand, two files, and the session itself.
"""

import asyncio
import time

from modules import better_stack
from modules.tui import app as tui
from modules.tui import theme

TRIES, WAIT_S = 200, 0.05


class PatientPilot:
    """`press` lets the screen settle; `click` waits until its target is there."""

    def __init__(self, app, pilot):
        self.app, self.pilot = app, pilot

    async def pause(self, delay=None):
        """Lets the app work."""
        await self.pilot.pause(delay)

    async def press(self, *keys):
        """One key after another, each answered before the next."""
        for key in keys:
            await self.pilot.press(key)
            await self.pilot.pause(WAIT_S)

    async def click(self, selector):
        """A click on the widget, once it is drawn."""
        for _ in range(TRIES):
            if any(widget.region.area for widget in self.app.screen.query(selector)):
                break
            await self.pilot.pause(WAIT_S)
        await self.pilot.click(selector)
        await self.pilot.pause(WAIT_S)


class FakeRun:
    """A run the test moves on by hand."""

    refuses = False

    def __init__(self, files):
        self.files, self.started, self.stop_asked = list(files), time.time(), None
        self.code, self.lines, self.said, self.closed = None, [], {}, False

    def start(self):
        if self.refuses:
            raise OSError("no more processes")

    def drain(self):
        lines, self.lines = self.lines, []
        return lines

    def report(self):
        return self.said

    def exit_code(self):
        return self.code

    def stop(self):
        self.stop_asked, self.code = 1.0, 1

    def close(self):
        self.closed = True

    def states(self, *states, **more):
        self.said = {"files": [{"path": str(path), "state": state} for path, state in zip(self.files, states)], **more}


def two_tapes(tmp_path, monkeypatch):
    """Two files and an interface that asks this computer nothing."""
    monkeypatch.setattr(better_stack, "notice_due", lambda: False)
    monkeypatch.setattr(theme.os_accent, "read", lambda: ("#637593", True))
    monkeypatch.setattr(tui, "INPUT_DIR", tmp_path / "input")
    files = [tmp_path / "tape one.mp4", tmp_path / "tape two.mkv"]
    for file in files:
        file.write_bytes(b"0" * 2000)
    return files


def drive(steps, paths=(), size=(110, 34), **options):
    """Runs `steps(app, pilot)` in the interface; returns the app."""

    async def session():
        app = tui.RestorerApp(paths, run_class=options.pop("run_class", FakeRun), **options)
        async with app.run_test(size=size) as pilot:
            await pilot.pause(0.2 if paths else 0)
            await steps(app, PatientPilot(app, pilot))
        return app

    return asyncio.run(session())


async def turn(app, pilot):
    """One tick of the clock."""
    app.tick()
    await pilot.pause()
