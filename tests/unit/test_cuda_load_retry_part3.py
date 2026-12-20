"""Path-scrubbing regressions for CUDA and host out-of-memory reporting."""

import subprocess
from unittest.mock import Mock

import pytest

from modules import memory_guard, oom_report, sync


@pytest.mark.parametrize(
    ("message", "host_allocation"),
    [
        (r"Failed in D:\tapes\.temp_work_tape (CUDA out of memory)", False),
        (r"D:\tapes\.temp_work_tape The paging file is too small for this operation", True),
        (r"Failed in D:\tapes\.temp_work_tape - Unrecoverable out of memory: declip", False),
        (r"D:\tapes\.temp_work_tape memory allocation of 1393644672 bytes failed", False),
        (r"Failed in D:\tapes\work - Unable to allocate 8.00 MiB for an array", True),
        (r"Failed reading D:\tapes\clip.wav (CUDA out of memory; 8.00 GiB/12.00 GiB)", False),
        ("Could not load /models/mel.ckpt (CUDA out of memory) into /tmp/out", False),
        (
            "See https://pytorch.org/docs/stable/notes/cuda.html#memory-management " "Unable to allocate 3.20 GiB for an array",
            True,
        ),
    ],
)
def test_unquoted_paths_never_hide_allocation_diagnostics(message, host_allocation):
    error = RuntimeError(message)
    assert memory_guard.is_out_of_memory(error)
    assert oom_report.is_allocation_failure(error) is host_allocation


def test_url_and_decimal_sizes_are_not_guessed_as_paths():
    message = "See https://pytorch.org/docs/stable/notes/cuda.html#memory-management " "Unable to allocate 3.20 GiB for an array"
    assert oom_report.diagnostic_message(RuntimeError(message)) == message


@pytest.mark.parametrize("diagnostic", ["Unable to allocate 3.20 GiB", "CUDA out of memory"])
def test_subprocess_output_keeps_diagnostic_after_stringified_command(diagnostic):
    output = f"Command ['worker'] returned non-zero exit status 1. {diagnostic}"
    error = subprocess.CalledProcessError(1, ["worker"], output=output)
    assert memory_guard.is_out_of_memory(error)


@pytest.mark.parametrize(
    ("suffix", "expected"),
    [
        (r"\aligned.wav", False),
        (" - Unable to allocate 8.00 MiB for an array", True),
    ],
)
def test_exact_apostrophe_work_path_is_scrubbed_without_losing_diagnostic(tmp_path, suffix, expected):
    work = tmp_path / ".temp_work_O'Brien Cannot allocate memory"
    work.mkdir()
    error = RuntimeError(f"Failed in {work}{suffix}")
    with memory_guard.guarding(work):
        assert memory_guard.is_out_of_memory(error) is expected


def test_unrecoverable_marker_survives_exact_work_path_scrubbing(tmp_path):
    work = tmp_path / ".temp_work_tape"
    work.mkdir()
    error = RuntimeError(f"Failed in {work} - Unrecoverable out of memory: declip")
    with memory_guard.guarding(work):
        assert memory_guard.is_unrecoverable_out_of_memory(error)


def test_shift_falls_back_for_apostrophe_oom_title(tmp_path, monkeypatch):
    work = tmp_path / ".temp_work_O'Brien Cannot allocate memory"
    work.mkdir()
    processed = work / "processed.wav"
    output = work / "aligned.wav"
    shift_file = Mock(side_effect=[False, True])
    monkeypatch.setattr(sync.sf, "read", Mock(return_value=([0.0], 44100)))
    monkeypatch.setattr(sync, "_calculate_cross_correlation_lag", Mock(return_value=0))
    monkeypatch.setattr(sync, "draw_progress_bar", Mock())
    monkeypatch.setattr(sync, "log_msg", Mock())
    monkeypatch.setattr(sync.stream_shift, "shift_file", shift_file)
    with memory_guard.guarding(work):
        result = sync._align_stems_shift(processed, processed, output)
    assert result == output
    assert shift_file.call_count == 2
