"""Startup and memory failures must reach the file or batch that can retry them."""

import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import restore_audio_hybrid as app
from modules import memory_guard, oom_report, process_start, processing, run_status, sync, two_pass_group_presets, utils


@pytest.fixture(autouse=True)
def isolate_retries(monkeypatch):
    monkeypatch.setattr(process_start, "_file", [])
    monkeypatch.setattr(process_start, "_seen", [])
    monkeypatch.setattr(process_start, "_pause", lambda *_args: True)


@pytest.mark.parametrize("stage", ["_extract_audio_step", "_run_processing_mode"])
def test_mandatory_start_failure_sets_resource_exit(tmp_path, stage):
    source = tmp_path / "source.mov"
    source.touch()
    error = subprocess.CalledProcessError(process_start.DLL_INIT_FAILED, ["ffmpeg"])
    with (
        patch.object(processing, "is_valid_video", return_value=False),
        patch.object(processing, "_log_video_duration", return_value=1),
        patch.object(processing, "_cleanup_work_dir"),
        patch.object(processing, "_extract_audio_step") as extract,
        patch.object(processing, "_run_processing_mode") as render,
        patch.object(app, "run_status"),
        patch.object(app, "separator_cache"),
    ):
        failing = {"_extract_audio_step": extract, "_run_processing_mode": render}[stage]
        failing.configure_mock(side_effect=error)
        assert not app._restore_tracked(0, source, "cpu")
    assert app._exit_status([source.name]) == process_start.EXIT_RESOURCE


def test_dependency_probe_retries_then_recovers():
    failed = subprocess.CompletedProcess(["ffmpeg"], process_start.DLL_INIT_FAILED, stderr=b"")
    success = subprocess.CompletedProcess(["ffmpeg"], 0)
    with patch.object(subprocess, "run", side_effect=[failed, success]) as run:
        assert oom_report.probe_succeeds("FFmpeg", ["ffmpeg"], MagicMock())
    assert run.call_count == 2


def test_exhausted_dependency_probe_returns_resource_status():
    failed = subprocess.CompletedProcess(["ffmpeg"], process_start.DLL_INIT_FAILED - 2**32, stderr=b"")
    with patch.object(subprocess, "run", return_value=failed) as run:
        assert app._dependency_failure() == process_start.EXIT_RESOURCE
    assert run.call_count == process_start.RETRIES + 1


@pytest.mark.parametrize("denoise", [processing._denoise_vocals_step, processing._denoise_background_step])
def test_stem_allocation_failure_never_returns_untreated_stem(denoise, tmp_path):
    with (
        patch.object(processing, "_existing_denoised_output", return_value=None),
        patch.object(processing._denoise_chunking, "reservation_gb", return_value=0),
        patch.object(processing._denoise_chunking, "duration_needs_chunking", return_value=False),
        patch.object(processing, "_denoise_whole", side_effect=MemoryError),
        pytest.raises(MemoryError),
    ):
        denoise(tmp_path / "in.wav", tmp_path)


def test_dtw_feature_allocation_failure_prevents_shift():
    with (
        patch.multiple(sync, librosa=object(), fastdtw=object()),
        patch.object(sync, "_load_dtw_features", side_effect=MemoryError),
        patch.object(sync, "_align_stems_shift") as shift,
        pytest.raises(MemoryError),
    ):
        sync._align_stems_dtw(Path("ref.wav"), Path("in.wav"), Path("out.wav"))
    shift.assert_not_called()


@pytest.mark.parametrize("stage", ["executor", "warp"])
@pytest.mark.parametrize("probe", ["import", "availability"])
def test_dtw_device_allocation_failure_prevents_fallback(stage, probe):
    features = np.zeros((2, 12))
    error = MemoryError()
    loader = MagicMock()
    available = loader.import_module.return_value.cuda.is_available
    failing_call = {"import": loader.import_module, "availability": available}[probe]
    failing_call.side_effect = error
    with (
        patch.multiple(sync, librosa=object(), fastdtw=object(), importlib=loader),
        patch.object(sync, "_load_dtw_features", return_value=(features, features, 1, None, None)),
        patch.object(sync, "_execute_parallel_dtw", wraps=sync._execute_parallel_dtw) as execute,
        patch.object(sync.concurrent.futures, "ProcessPoolExecutor", side_effect=AssertionError("CPU fallback")) as pool,
        patch.object(sync.sf, "info", return_value=SimpleNamespace(frames=8192)),
        patch.object(sync, "_warp_aligned_audio_cpu") as cpu_warp,
        patch.object(sync, "_align_stems_shift") as shift,
    ):
        if stage == "warp":
            execute.return_value = [[(0, 0), (1, 1)]]
        with pytest.raises(MemoryError) as caught:
            sync._align_stems_dtw(Path("ref.wav"), Path("in.wav"), Path("out.wav"))
    assert caught.value is error
    failing_call.assert_called_once()
    pool.assert_not_called()
    cpu_warp.assert_not_called()
    shift.assert_not_called()


@pytest.mark.parametrize("check", [sync._should_use_gpu_dtw, sync._cuda_ready])
def test_dtw_missing_torch_still_allows_cpu(check):
    with patch.object(sync, "importlib") as loader:
        loader.import_module.side_effect = ImportError("torch unavailable")
        assert check() is False


@pytest.mark.parametrize("operation", ["write", "SoundFile"])
def test_gpu_save_allocation_failure_prevents_shift(tmp_path, operation):
    """Exercise the atomic writer and the outer DTW fallback, including the temporary WAV's header check."""
    audio = np.zeros((8192, 2), dtype=np.float32)
    features = np.zeros((2, 12))
    error = MemoryError()
    with (
        patch.multiple(sync, librosa=object(), fastdtw=object()),
        patch.object(sync, "_load_dtw_features", return_value=(features, features, 1, None, None)),
        patch.object(sync, "_execute_parallel_dtw", return_value=[[(0, 0), (1, 1)]]),
        patch.object(sync.sf, "info", return_value=SimpleNamespace(frames=len(audio), channels=2, subtype="FLOAT")),
        patch.object(sync, "_cuda_ready", return_value=True),
        patch.object(sync, "_read_for_warp", return_value=(audio, 44100)),
        patch.object(sync, "_apply_warp_gpu", return_value=audio),
        patch.object(utils, "_is_audio_candidate", return_value=True),
        patch.object(utils.sf, "write") as write,
        patch.object(utils.sf, "SoundFile") as header,
        patch.object(sync, "_align_stems_shift") as shift,
    ):
        failing_call = {"write": write, "SoundFile": header}[operation]
        failing_call.side_effect = error
        with pytest.raises(MemoryError) as caught:
            sync._align_stems_dtw(tmp_path / "ref.wav", tmp_path / "in.wav", tmp_path / "out.wav")
    failing_call.assert_called_once()
    shift.assert_not_called()
    assert caught.value is error


@pytest.mark.parametrize("failure", ["remove", "output", "input", "both"])
def test_cpu_warp_cleanup_failure_preserves_allocation_error(failure):
    features = np.zeros((2, 12))
    error = MemoryError()
    source, target = MagicMock(), MagicMock()
    source.__enter__.return_value = SimpleNamespace(frames=8192, samplerate=44100, channels=2)
    if failure in ("output", "both"):
        target.__exit__.side_effect = OSError("flush failed")
    if failure in ("input", "both"):
        source.__exit__.side_effect = OSError("close failed")
    with (
        patch.multiple(sync, librosa=object(), fastdtw=object()),
        patch.object(sync, "_load_dtw_features", return_value=(features, features, 1, None, None)),
        patch.object(sync, "_execute_parallel_dtw", return_value=[[(0, 0), (1, 1)]]),
        patch.object(sync.sf, "info", return_value=SimpleNamespace(frames=8192, subtype="FLOAT")),
        patch.object(sync, "_cuda_ready", return_value=False),
        patch.object(sync.sf, "SoundFile", side_effect=[source, target]),
        patch.object(sync, "_warp_block_cpu", side_effect=error) as warp,
        patch.object(sync, "_remove_if_exists", side_effect=PermissionError if failure == "remove" else None) as cleanup,
        patch.object(sync, "_align_stems_shift") as shift,
        pytest.raises(MemoryError) as caught,
    ):
        sync._align_stems_dtw(Path("ref.wav"), Path("in.wav"), Path("out.wav"))
    warp.assert_called_once()
    target.__exit__.assert_called_once()
    source.__exit__.assert_called_once()
    cleanup.assert_called_once_with(Path("out.tmp.wav"))
    shift.assert_not_called()
    assert caught.value is error


def test_gpu_allocation_failure_prevents_cpu_warp():
    torch = MagicMock()
    torch.cuda.is_available.return_value = True
    torch.from_numpy.side_effect = RuntimeError("CUDA out of memory")
    with patch.object(sync.importlib, "import_module", return_value=torch), pytest.raises(RuntimeError, match="CUDA out of memory"):
        sync._apply_warp_gpu(np.zeros((10, 2)), iter)


def test_child_memory_traceback_cannot_drop_a_preset():
    child = subprocess.CalledProcessError(1, ["python"], output="Traceback (most recent call last):\n  ...\nMemoryError\n")
    wrapper = RuntimeError("preset failed")
    wrapper.__cause__ = child
    with patch.object(two_pass_group_presets, "_preset_render", side_effect=wrapper), pytest.raises(RuntimeError, match="preset failed"):
        two_pass_group_presets.render_preset(SimpleNamespace(renders={}), None, None, "test", {})


def test_a_filename_is_not_a_memory_traceback():
    child = subprocess.CalledProcessError(1, ["python"], output="Reading MemoryError.mov\n")
    assert not memory_guard.is_out_of_memory(child)


@pytest.mark.parametrize("stem", ["Out of Memory", "Can't allocate - Out of Memory"])
def test_corrupt_cached_audio_can_be_replaced_despite_its_name(tmp_path, stem):
    work = tmp_path / f".temp_work_{stem}"
    work.mkdir()
    cached = work / "original.wav"
    cached.write_bytes(bytes(2048))
    with memory_guard.guarding(work):
        assert not utils.is_valid_audio(cached)


def test_allocation_failure_after_quoted_audio_path_still_escapes(tmp_path):
    cached = tmp_path / "original.wav"
    cached.write_bytes(bytes(2048))
    error = RuntimeError(f"Error opening {str(cached)!r}: Out of memory.")
    with patch.object(utils.sf, "SoundFile", side_effect=error), pytest.raises(RuntimeError) as caught:
        utils.is_valid_audio(cached)
    assert caught.value is error


def test_exhausted_launch_failure_reaches_solo_retry(tmp_path):
    source = Path("tape.mov")
    exhausted = OSError("paging file too small")
    exhausted.winerror = process_start.COMMITMENT_LIMIT
    attempts = [exhausted] * (process_start.RETRIES + 1) + [0]
    with patch.object(app, "_child_status", side_effect=attempts) as launch:
        assert app._restore_in_child(source, tmp_path) == process_start.EXIT_RESOURCE
        assert app._retry_alone([source], tmp_path) == []
    assert launch.call_args.args[2] is True


def test_progress_is_disjoint_from_other_tape_logs(tmp_path):
    progress = app.progress_path(tmp_path, Path("a.mov"))
    assert progress != app.batch_log_path(tmp_path, Path("a.progress.mov"))
    assert progress.suffix != ".log"


def test_subsecond_run_finishes_at_one():
    assert run_status.Run([0.5], done_s=0.5).fraction() == 1.0


def test_subsecond_batch_finishes_at_one():
    assert run_status.Batch({"a": 0.2, "b": 0.3}, finished={"a", "b"}).fraction() == 1.0
