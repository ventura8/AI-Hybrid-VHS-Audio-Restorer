#!/usr/bin/env python3
"""What start.bat and start.sh open: the full-screen interface, or the plain console where it cannot run.

`restore_audio_hybrid.py` is the plain console and does every restoration, the interface's too (as a child). It is
loaded only when it is needed here: it brings torch, and this process stays open for as long as the run takes.
"""

import subprocess
import sys
from pathlib import Path

from modules.tui import launch

CONSOLE = Path(__file__).resolve().with_name("restore_audio_hybrid.py")


def _in_new_interpreter(argv):
    """The plain console as a child in this terminal; Ctrl+C reaches it too, and this waits for how it ends."""
    child = subprocess.Popen([sys.executable, str(CONSOLE), *argv])
    while True:
        try:
            return child.wait()
        except KeyboardInterrupt:
            continue


def main():
    """Runs the app; returns the process exit status."""
    outcome = launch.run(sys.argv[1:])
    if not isinstance(outcome, launch.PlainConsole):
        return outcome
    if outcome.fresh:
        return _in_new_interpreter(outcome.argv)
    import restore_audio_hybrid

    sys.argv[1:] = outcome.argv
    return restore_audio_hybrid.main()


if __name__ == "__main__":
    sys.exit(main())
