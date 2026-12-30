#!/usr/bin/env python3
"""What start.bat and start.sh open: the full-screen interface, or the plain console where it cannot run.

`restore_audio_hybrid.py` is the plain console and does every restoration, the interface's too (as a child). It is
loaded only when it is needed here: it brings torch, and this process stays open for as long as the run takes.
"""

import sys

from modules.tui import launch


def main():
    """Runs the app; returns the process exit status."""
    outcome = launch.run(sys.argv[1:])
    if not isinstance(outcome, launch.PlainConsole):
        return outcome
    import restore_audio_hybrid

    sys.argv[1:] = outcome.argv
    return restore_audio_hybrid.main()


if __name__ == "__main__":
    sys.exit(main())
