"""A child's unrecoverable out-of-memory line survives in the command's output tail (`modules/utils.py`)."""

import re
import subprocess
from unittest.mock import MagicMock

from modules import utils
from modules.memory_guard import UNRECOVERABLE_MARKER, is_unrecoverable_out_of_memory

TQDM_RE = re.compile(r"(\d+)%\s*[|:]")


def _tail(lines):
    """The output tail `_monitor_process_output` keeps for a child that printed `lines`."""
    proc = MagicMock()
    proc.stdout.readline.side_effect = [*lines, ""]
    proc.poll.return_value = 0
    return list(utils._monitor_process_output(proc, 0.0, None, "x", TQDM_RE))


def test_the_marker_survives_more_than_twenty_lines_after_it():
    marker = f"RuntimeError: {UNRECOVERABLE_MARKER} cathar declip: no memory\n"
    tail = _tail(["start\n", marker, *[f"cleanup {i}\n" for i in range(25)]])
    assert tail[0] == marker
    assert tail[1:] == [f"cleanup {i}\n" for i in range(5, 25)]
    assert is_unrecoverable_out_of_memory(subprocess.CalledProcessError(1, ["x"], output="".join(tail)))


def test_a_marker_still_in_the_tail_is_not_repeated():
    marker = f"{UNRECOVERABLE_MARKER} x\n"
    assert _tail(["a\n", marker, "b\n"]) == ["a\n", marker, "b\n"]


def test_without_a_marker_the_tail_is_the_last_twenty_lines():
    assert _tail([f"{i}\n" for i in range(30)]) == [f"{i}\n" for i in range(10, 30)]
