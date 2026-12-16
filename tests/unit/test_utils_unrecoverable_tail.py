"""A child's unrecoverable out-of-memory line survives in the command's output tail (`modules/utils.py`)."""

import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from modules import process_watchdog, two_pass_group_presets, two_pass_presets, utils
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


def _failed_preset(line, expired):
    cleanup = [f"cleanup {i}\n" for i in range(25)]
    child = MagicMock(returncode=1)
    child.stdout.readline.side_effect = ["Traceback (most recent call last):\n", line, *cleanup, ""]
    child.poll.return_value = 1
    group = SimpleNamespace(renders={})
    with (
        patch.object(utils, "_start_process", return_value=child),
        patch.object(utils, "log_msg"),
        patch.object(two_pass_presets, "read_result", return_value=None),
        patch.object(two_pass_presets, "dump_strategy"),
        patch.object(two_pass_presets, "child_timeout", return_value=60),
        patch.object(process_watchdog, "Watchdog") as watchdog,
        patch.object(two_pass_presets, "child_command", return_value=["python"]),
        patch.object(two_pass_group_presets, "_preset_render") as render,
    ):
        watchdog.return_value.__enter__.return_value.fired = expired
        render.side_effect = lambda *_: two_pass_presets.run_child(Path("in.wav"), Path("preset"), "apl", {}, Path("overlay"))
        two_pass_group_presets.render_preset(group, None, None, "test", {})
    watchdog.assert_called_once_with(child.pid, 60)
    child.wait.assert_called_once()
    return group.renders


@pytest.mark.parametrize(
    "line",
    [
        "MemoryError\n",
        "MemoryError: allocation failed\n",
        "RuntimeError: CUDA out of memory\n",
        "numpy._core._exceptions._ArrayMemoryError: Unable to allocate 8.00 MiB\n",
        "DefaultCPUAllocator: not enough memory\n",
        "memory allocation of 4096 bytes failed\n",
        "cudaErrorMemoryAllocation\n",
        "OSError: [WinError 1455] The paging file is too small\n",
    ],
)
@pytest.mark.parametrize("expired", [False, True])
def test_preset_child_memory_error_survives_cleanup(line, expired):
    with pytest.raises(RuntimeError, match="preset render") as caught:
        _failed_preset(line, expired)
    assert isinstance(caught.value.__cause__, subprocess.TimeoutExpired if expired else subprocess.CalledProcessError)
    assert caught.value.__cause__.output == line + "".join(f"cleanup {i}\n" for i in range(5, 25))


def test_ordinary_timeout_still_excludes_only_the_preset():
    assert _failed_preset("Waiting for worker\n", expired=True) == {}


@pytest.mark.parametrize("line", ["MemoryError.mov\n", f"Error opening '{UNRECOVERABLE_MARKER} tape.wav': Format not recognised.\n"])
def test_memory_error_filename_does_not_extend_tail(line):
    cleanup = ["cleanup\n"] * 25
    assert _tail([line, *cleanup]) == cleanup[-20:]
    assert not is_unrecoverable_out_of_memory(RuntimeError(line))


@pytest.mark.parametrize(
    "earlier",
    ["MemoryError\n", f"Error opening '{UNRECOVERABLE_MARKER} tape.wav': Out of memory.\n"],
)
def test_explicit_marker_takes_priority_over_memory_tracebacks(earlier):
    marker = f"{UNRECOVERABLE_MARKER} cathar declip\n"
    cleanup = ["cleanup\n"] * 25
    assert _tail([earlier, marker, "MemoryError\n", *cleanup]) == [marker, *cleanup[-20:]]
