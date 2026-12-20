"""Out of memory is reported as out of memory, never as a missing dependency or a corrupt model."""

import subprocess
from unittest.mock import MagicMock, patch

import pytest

import restore_audio_hybrid
from modules import memory_guard, oom_report, process_start, processing, utils


def _paging_error():
    error = OSError("[WinError 1455] The paging file is too small for this operation to complete")
    error.winerror = 1455
    return error


@pytest.mark.parametrize(
    "exc",
    [
        MemoryError(),
        _paging_error(),
        RuntimeError("[enforce fail at alloc_cpu.cpp:121] DefaultCPUAllocator: not enough memory: you tried to allocate 8 bytes"),
        ValueError("Unable to allocate 3.2 GiB for an array"),
    ],
)
def test_allocation_failures_are_recognised(exc):
    assert oom_report.is_allocation_failure(exc)


def test_allocation_failure_found_in_the_cause_chain():
    try:
        try:
            raise _paging_error()
        except OSError as inner:
            raise RuntimeError("Model file is corrupt or incomplete") from inner
    except RuntimeError as outer:
        assert oom_report.is_allocation_failure(outer)


def test_other_failures_are_not_allocation_failures():
    error = OSError("not found")
    error.winerror = 2
    assert not oom_report.is_allocation_failure(error)
    assert not oom_report.is_allocation_failure(RuntimeError("bad checksum"))


def _completed(code, stderr=b""):
    return subprocess.CompletedProcess([], code, stderr=stderr)


def test_probe_reports_success_and_a_missing_tool():
    log = MagicMock()
    with patch("modules.oom_report.subprocess.run", return_value=_completed(0)):
        assert oom_report.probe_succeeds("X", ["x"], log)
    with patch("modules.oom_report.subprocess.run", return_value=_completed(1, b"ModuleNotFoundError")):
        assert not oom_report.probe_succeeds("X", ["x"], log)
    with patch("modules.oom_report.subprocess.run", side_effect=FileNotFoundError("x")):
        assert not oom_report.probe_succeeds("X", ["x"], log)
    log.assert_not_called()


def test_probe_import_out_of_memory_raises_memory_error():
    log = MagicMock()
    stderr = b"Traceback...\nOSError: [WinError 1455] The paging file is too small for this operation to complete"
    with patch("modules.oom_report.subprocess.run", return_value=_completed(1, stderr)):
        with pytest.raises(MemoryError) as raised:
            oom_report.probe_succeeds("Audio-Separator", ["audio-separator"], log)
    assert memory_guard.is_out_of_memory(raised.value)
    assert "Out of memory" in log.call_args.args[0]


def test_probe_spawn_out_of_memory_raises_memory_error():
    with patch("modules.oom_report.subprocess.run", side_effect=_paging_error()), patch("modules.process_start._pause", return_value=True):
        with pytest.raises(oom_report.DependencyStartFailure):
            oom_report.probe_succeeds("FFmpeg", ["ffmpeg"], MagicMock())


@pytest.fixture
def filter_probe(monkeypatch):
    """Only the filter listing can fail, after both version checks succeed."""
    listing = MagicMock(return_value=subprocess.CompletedProcess([], 0, stdout=b" TSC arnndn A->A\n"))

    def run(command, **kwargs):
        if command[-1] == "-version":
            return _completed(0)
        assert command == [utils.FFMPEG_BIN, "-filters"]
        result = listing()
        if kwargs.get("check"):
            result.check_returncode()
        return result

    monkeypatch.setattr(utils, "PROCESS_MODE", "arnndn_speech")
    monkeypatch.setattr(utils, "log_msg", MagicMock())
    monkeypatch.setattr(process_start, "_pause", lambda *_args: True)
    monkeypatch.setattr(subprocess, "run", run)
    utils._ffmpeg_has_filter.cache_clear()
    yield listing
    utils._ffmpeg_has_filter.cache_clear()


@pytest.fixture(params=["dll", "signed_dll", "paging"])
def start_failure(request):
    if request.param == "paging":
        return _paging_error()
    code = process_start.DLL_INIT_FAILED
    return _completed(code if request.param == "dll" else code - 2**32)


def test_filter_probe_recovers_and_caches_success(filter_probe, start_failure):
    filter_probe.side_effect = [start_failure, filter_probe.return_value]
    assert restore_audio_hybrid._dependency_failure() is None
    assert utils.ffmpeg_has_filter("arnndn")
    assert filter_probe.call_count == 2


def test_exhausted_filter_probe_exits_resource_without_caching_failure(filter_probe, start_failure):
    attempts = process_start.RETRIES + 1
    filter_probe.side_effect = [start_failure] * attempts + [filter_probe.return_value]
    assert restore_audio_hybrid._dependency_failure() == process_start.EXIT_RESOURCE
    assert filter_probe.call_count == attempts
    assert restore_audio_hybrid._dependency_failure() is None
    assert filter_probe.call_count == attempts + 1


def test_filter_probe_distinguishes_a_missing_filter(filter_probe):
    filter_probe.return_value.stdout = b" TSC arnndn_extra A->A\n"
    assert restore_audio_hybrid._dependency_failure() == restore_audio_hybrid.EXIT_NOTHING_RAN
    filter_probe.assert_called_once()


def test_check_dependencies_never_calls_out_of_memory_missing():
    with patch("modules.oom_report.subprocess.run", return_value=_completed(1, b"MemoryError")), patch.object(utils, "log_msg") as log:
        with pytest.raises(MemoryError):
            utils.check_dependencies("auto")
    assert not any("Missing" in str(call.args[0]) for call in log.call_args_list)


def test_entry_point_exits_failed_on_dependency_out_of_memory(capsys):
    with patch.object(restore_audio_hybrid, "check_dependencies", side_effect=MemoryError()):
        assert restore_audio_hybrid._dependency_failure() == restore_audio_hybrid.EXIT_TASKS_FAILED
    assert "Out of memory" in capsys.readouterr().out
    with patch.object(restore_audio_hybrid, "check_dependencies", return_value=False):
        assert restore_audio_hybrid._dependency_failure() == restore_audio_hybrid.EXIT_NOTHING_RAN
    with patch.object(restore_audio_hybrid, "check_dependencies", return_value=True):
        assert restore_audio_hybrid._dependency_failure() is None


def _corrupt_after_oom():
    try:
        raise RuntimeError("DefaultCPUAllocator: not enough memory")
    except RuntimeError as inner:
        try:
            raise ValueError("Model file is corrupt or incomplete; delete it") from inner
        except ValueError as outer:
            return outer


def test_model_load_out_of_memory_keeps_the_file():
    separator = MagicMock()
    separator.load_model.side_effect = _corrupt_after_oom()
    with patch.object(processing, "_purge_corrupted_model_file") as purge, patch.object(processing, "log_msg") as log:
        with pytest.raises(MemoryError):
            processing._load_separator_model(separator, "model.ckpt")
    purge.assert_not_called()
    assert any("do not delete" in str(call.args[0]) for call in log.call_args_list)


def test_model_retry_out_of_memory_raises_memory_error():
    separator = MagicMock()
    separator.load_model.side_effect = [RuntimeError("bad header"), _corrupt_after_oom()]
    with patch.object(processing, "_purge_corrupted_model_file") as purge, patch.object(processing, "log_msg"):
        with pytest.raises(MemoryError):
            processing._load_separator_model(separator, "model.ckpt")
    purge.assert_called_once()


def test_model_retry_other_failure_propagates():
    separator = MagicMock()
    separator.load_model.side_effect = [RuntimeError("bad header"), RuntimeError("still bad")]
    with patch.object(processing, "_purge_corrupted_model_file"), patch.object(processing, "log_msg"):
        with pytest.raises(RuntimeError, match="still bad"):
            processing._load_separator_model(separator, "model.ckpt")


@pytest.mark.parametrize("exc", [ConnectionError("reset"), TimeoutError("slow")])
def test_transient_failure_loads_once_more_without_purging(exc):
    """A download or network failure retries even when purge kept the file."""
    load = MagicMock(side_effect=[exc, None])
    purge = MagicMock(return_value=False)
    oom_report.load_model_or_purge(load, "model.ckpt", purge, MagicMock())
    assert load.call_count == 2


def test_permanent_failure_on_a_kept_file_raises():
    """A non-transient failure on a file purge kept raises without a retry."""
    load = MagicMock(side_effect=RuntimeError("bad header"))
    with pytest.raises(RuntimeError):
        oom_report.load_model_or_purge(load, "model.ckpt", MagicMock(return_value=False), MagicMock())
    assert load.call_count == 1


def test_transient_found_in_the_cause_chain():
    """A wrapped network error still counts as transient."""
    try:
        try:
            raise ConnectionError("reset")
        except ConnectionError as inner:
            raise ValueError("download failed") from inner
    except ValueError as outer:
        assert oom_report.is_transient_failure(outer)
