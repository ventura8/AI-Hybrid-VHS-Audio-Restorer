"""Second half of the CUDA load retry and host-OOM guard tests (split to keep maintainability index >= 20)."""

import errno
import subprocess
from contextlib import nullcontext
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import modules.separator_cache as cache
from modules import memory_guard, oom_report, processing, two_pass_group_presets
from tests.unit.test_cuda_load_retry import _assert_exhausted, _get, _vr_separator


@pytest.fixture(name="waits")
def _waits(monkeypatch):
    """Observe cleanup, logging and sleep without touching CUDA or the clock."""
    events = Mock()
    monkeypatch.setattr(cache, "_ENTRIES", {})
    monkeypatch.setattr(cache, "_free_device_memory", events.free)
    monkeypatch.setattr(cache, "log_msg", events.log)
    # The pre-retry implementation has no clock. Its tests must reach the load.
    monkeypatch.setattr(cache, "time", events, raising=False)
    monkeypatch.setattr(cache, "enabled", lambda: True)
    return events


def _windows_error(code):
    error = OSError("localized")
    error.winerror = code
    return error


@pytest.mark.parametrize(
    "host",
    [
        OSError(errno.ENOMEM, "Cannot allocate memory"),
        OSError(errno.ENOMEM, "localized"),
        RuntimeError("Cannot allocate memory"),
        RuntimeError("CUDA loader: out of memory on CPU"),
        _windows_error(8),
        _windows_error(14),
    ],
)
def test_host_failure_precedes_cuda(waits, host):
    error = RuntimeError("CUDA out of memory")
    error.__cause__ = host
    load = Mock(side_effect=error)
    purge = Mock()
    with pytest.raises(MemoryError) as caught:
        _get(lambda: oom_report.load_model_or_purge(load, "mel", purge, Mock()))
    assert caught.value.__cause__ is error
    load.assert_called_once()
    purge.assert_not_called()
    waits.sleep.assert_not_called()


@pytest.fixture(name="stem")
def _stem(monkeypatch):
    """Exercise both public stage callers and their normal fallback without files or hardware."""
    monkeypatch.setattr(processing, "log_msg", Mock())
    monkeypatch.setattr(processing, "_existing_denoised_output", Mock(return_value=None))
    monkeypatch.setattr(processing._denoise_chunking, "duration_needs_chunking", Mock(return_value=False))
    monkeypatch.setattr(processing._denoise_chunking, "reservation_gb", Mock(return_value=0))
    monkeypatch.setattr(processing._ram_reservations, "reserved", Mock(return_value=nullcontext()))
    load = Mock()
    monkeypatch.setattr(processing, "_loaded_separator", lambda *_: _get(load))
    return load


@pytest.mark.parametrize("stage", [processing._denoise_vocals_step, processing._denoise_background_step])
def test_stem_exhaustion_fails_the_file(waits, stem, stage):
    errors = [RuntimeError("CUDA out of memory") for _ in range(21)]
    stem.side_effect = errors
    with pytest.raises(RuntimeError) as caught:
        stage(Path("stem.wav"), Path("out"))
    assert caught.value is errors[0]
    _assert_exhausted(stem, waits)


def test_ordinary_stem_failure_keeps_fallback(waits, stem):
    stem.side_effect = RuntimeError("bad checkpoint")
    source = Path("stem.wav")
    assert processing._denoise_vocals_step(source, Path("out")) is source
    stem.assert_called_once()
    waits.sleep.assert_not_called()


def _wrapped(error, depth, link="__cause__"):
    for _ in range(depth):
        wrapper = RuntimeError("loading checkpoint")
        setattr(wrapper, link, error)
        error = wrapper
    return error


@pytest.mark.parametrize(("depth", "link"), [(4, "__cause__"), (8, "__cause__"), (1024, "__context__")])
def test_stem_preserves_deep_cuda_failure(waits, stem, depth, link):
    error = _wrapped(RuntimeError("CUDA out of memory"), depth, link)
    stem.side_effect = error
    with pytest.raises(RuntimeError) as caught:
        processing._denoise_vocals_step(Path("stem.wav"), Path("out"))
    assert caught.value is error
    _assert_exhausted(stem, waits)


def test_deep_host_failure_prevents_gpu_retry_and_stem_fallback(waits, stem):
    error = RuntimeError("CUDA out of memory")
    error.__cause__ = _wrapped(MemoryError(), 32)
    stem.side_effect = error
    with pytest.raises(RuntimeError) as caught:
        processing._denoise_background_step(Path("stem.wav"), Path("out"))
    assert caught.value is error
    stem.assert_called_once()
    waits.sleep.assert_not_called()


def test_exception_chain_stops_at_first_repeated_exception():
    outer = RuntimeError("wrapper")
    inner = RuntimeError("wrapper")
    outer.__cause__ = inner
    inner.__context__ = outer
    assert list(islice(oom_report.exception_chain(outer), 3)) == [outer, inner]


@pytest.fixture(name="float_writer")
def _float_writer(monkeypatch):
    writer = Mock()
    monkeypatch.setattr(processing, "sf", SimpleNamespace(info=Mock(return_value=SimpleNamespace(subtype="PCM_16"))))
    monkeypatch.setattr(processing, "_write_float_blocks_atomic", writer)
    monkeypatch.setattr(processing, "log_msg", Mock())
    return writer


@pytest.mark.parametrize(
    "error",
    [
        MemoryError(),
        OSError(errno.ENOMEM, "localized"),
        RuntimeError("Traceback...\nMemoryError\r\n"),
        RuntimeError("Error opening 'stem.wav': Internal malloc () failed."),
    ],
)
def test_float_pcm_allocation_failure_fails_the_stem(float_writer, error):
    float_writer.side_effect = error
    with pytest.raises(type(error)) as caught:
        processing._ensure_float_pcm(Path("stem.wav"))
    assert caught.value is error


@pytest.mark.parametrize(
    "message",
    [
        "unsupported format",
        "Error opening 'MemoryError.wav': System error.",
        "Error opening 'CUDA out of memory.wav': Format not recognised.",
        "Error opening 'Cannot allocate memory.wav': System error.",
        'Error opening "O\'Brien MemoryError.wav": System error.',
    ],
)
def test_float_pcm_ordinary_failure_keeps_original_stem(float_writer, message):
    source = Path("stem.wav")
    float_writer.side_effect = RuntimeError(message)
    assert processing._ensure_float_pcm(source) is source
    float_writer.assert_called_once()


@pytest.mark.parametrize("title", ["MemoryError", "CUDA out of memory", "Cannot allocate memory"])
@pytest.mark.parametrize("two_paths", [False, True])
def test_resume_keeps_readable_stem_when_filename_mentions_memory(tmp_path, float_writer, stem, monkeypatch, title, two_paths):
    """Windows can deny replacement while the existing PCM_16 file remains readable."""
    output = tmp_path / f".temp_work_{title}" / "denoised" / "clean.wav"
    output.parent.mkdir(parents=True)
    output.write_bytes(b"pcm16")
    monkeypatch.setattr(processing._existing_denoised_output, "return_value", output)
    temp_path = output.with_name(f"{output.stem}.float.tmp{output.suffix}")
    error = (
        PermissionError(errno.EACCES, "Permission denied", str(temp_path), None, str(output))
        if two_paths
        else PermissionError(errno.EACCES, "Permission denied", str(output))
    )
    float_writer.side_effect = error
    assert processing._denoise_full_audio_step(Path(f"{title}.mkv"), output.parent) is output
    float_writer.assert_called_once()
    stem.assert_not_called()


def test_subprocess_command_filename_is_not_mistaken_for_oom(waits, stem):
    stem.side_effect = subprocess.CalledProcessError(1, ["ffmpeg", "-i", "Cannot allocate memory.mkv"])
    source = Path("stem.wav")
    assert processing._denoise_vocals_step(source, Path("out")) is source
    stem.assert_called_once()
    waits.sleep.assert_not_called()


@pytest.mark.parametrize(
    "stage", [processing._denoise_vocals_step, processing._denoise_background_step, processing._denoise_full_audio_step]
)
def test_denoise_resume_retries_interrupted_conversion(monkeypatch, float_writer, stem, stage):
    """The first invocation produced a clean stem before running out of RAM."""
    source, output = Path("input.wav"), Path("out/clean.wav")
    monkeypatch.setattr(processing._existing_denoised_output, "side_effect", [None, output])
    denoise = Mock(return_value=output)
    monkeypatch.setattr(processing, "_denoise_whole", denoise)
    float_writer.side_effect = [MemoryError(), None]
    with pytest.raises(MemoryError):
        stage(source, output.parent)
    assert stage(source, output.parent) == output
    denoise.assert_called_once()
    assert [attempt.args[0] for attempt in float_writer.call_args_list] == [output, output]


@pytest.mark.parametrize("failed", [0, 1])
def test_separation_resume_finishes_only_unconverted_stems(monkeypatch, float_writer, failed):
    """A failure on the second stem leaves the first in float PCM across invocations."""
    source = Path("input.wav")
    pair = Path("out/vocals.wav"), Path("out/background.wav")
    converted = set()

    def write(path, info, temp_path):
        if path == pair[failed] and float_writer.call_count == failed + 1:
            raise MemoryError()
        converted.add(path)

    float_writer.side_effect = write
    monkeypatch.setattr(
        processing.sf.info, "side_effect", lambda name: SimpleNamespace(subtype="FLOAT" if Path(name) in converted else "PCM_16")
    )
    monkeypatch.setattr(processing, "_verify_separation_output", Mock(return_value=pair))
    with pytest.raises(MemoryError):
        processing._resolve_separation_result(Path("out"), source, pair)
    assert processing._separate_stems_step(source, Path("out")) == pair
    assert converted == set(pair)
    assert float_writer.call_count == 3


def test_vr_host_oom_fails_stem_without_wait(waits, stem, monkeypatch):
    load = Mock(side_effect=OSError(errno.ENOMEM, "localized"))
    stem.return_value = _vr_separator("UVR-DeNoise.pth", load)
    monkeypatch.setattr(processing._tape_context, "scaled_input", lambda source, _: source)
    with pytest.raises(OSError) as caught:
        processing._denoise_background_step(Path("stem.wav"), Path("out"))
    assert caught.value is load.side_effect
    load.assert_called_once()
    waits.sleep.assert_not_called()


class _AudioExportError(RuntimeError):
    """Mirror audio_separator.separator.exceptions.AudioExportError without requiring the ml group."""

    def __init__(self, message, *, path, backend):
        super().__init__(message)
        self.path = path
        self.backend = backend


def _export_failure(target, cause):
    err = _AudioExportError(f"Failed to publish audio output {target} with soundfile: {cause}", path=target, backend="soundfile")
    err.__cause__ = cause
    return err


def _setup_denoise_work(tmp_path, title, monkeypatch, stem):
    work_dir = tmp_path / f".temp_work_{title}"
    out_dir = work_dir / "denoised_vocals"
    out_dir.mkdir(parents=True)
    input_wav = work_dir / "vocals.wav"
    input_wav.write_bytes(b"wav")
    separator = SimpleNamespace(model_instance=None, model_filename="UVR-DeNoise-Lite.pth", separate=Mock())
    stem.return_value = separator
    monkeypatch.setattr(processing._tape_context, "scaled_input", lambda source, _: source)
    return input_wav, out_dir, separator


def test_stem_export_error_keeps_fallback_when_work_dir_intact(tmp_path, waits, stem, monkeypatch):
    """audio-separator unlinks its dot-prefixed mkstemp file before AudioExportError reaches processing."""
    input_wav, out_dir, separator = _setup_denoise_work(tmp_path, "tape", monkeypatch, stem)
    temp_path = out_dir / ".vocals_(No Noise).wav.abcd1234.wav"
    separator.separate.side_effect = _export_failure(
        out_dir / "vocals_(No Noise).wav", RuntimeError(f"Error opening {str(temp_path)!r}: System error.")
    )
    assert processing._denoise_vocals_step(input_wav, out_dir) is input_wav
    waits.sleep.assert_not_called()


def test_stem_export_error_fails_when_output_dir_vanished(tmp_path, waits, stem, monkeypatch):
    input_wav, out_dir, separator = _setup_denoise_work(tmp_path, "tape", monkeypatch, stem)
    temp_path = out_dir / ".vocals_(No Noise).wav.abcd1234.wav"
    out_dir.rmdir()
    separator.separate.side_effect = _export_failure(
        out_dir / "vocals_(No Noise).wav", RuntimeError(f"Error opening {str(temp_path)!r}: System error.")
    )
    with pytest.raises(_AudioExportError):
        processing._denoise_vocals_step(input_wav, out_dir)


@pytest.mark.parametrize("title", ["Cannot allocate memory", "O'Brien Cannot allocate memory", "Out of memory", "MemoryError"])
@pytest.mark.parametrize("with_cause", [True, False])
def test_stem_export_permission_error_keeps_fallback_for_oom_titles(tmp_path, waits, stem, monkeypatch, title, with_cause):
    input_wav, out_dir, separator = _setup_denoise_work(tmp_path, title, monkeypatch, stem)
    target = out_dir / "vocals_(No Noise).wav"
    temp_path = out_dir / ".vocals_(No Noise).wav.abcd1234.wav"
    perm = PermissionError(errno.EACCES, "Permission denied", str(temp_path), None, str(target))
    separator.separate.side_effect = (
        _export_failure(target, perm)
        if with_cause
        else _AudioExportError(f"Failed to publish audio output {target} with soundfile: {perm}", path=target, backend="soundfile")
    )
    assert processing._denoise_vocals_step(input_wav, out_dir) is input_wav
    waits.sleep.assert_not_called()


@pytest.mark.parametrize("cause_kind", ["memory", "malloc"])
def test_stem_export_real_oom_still_fails_the_file(tmp_path, waits, stem, monkeypatch, cause_kind):
    input_wav, out_dir, separator = _setup_denoise_work(tmp_path, "tape", monkeypatch, stem)
    temp_path = out_dir / ".vocals_(No Noise).wav.abcd1234.wav"
    cause = MemoryError() if cause_kind == "memory" else RuntimeError(f"Error opening {str(temp_path)!r}: Internal malloc () failed.")
    separator.separate.side_effect = _export_failure(out_dir / "vocals_(No Noise).wav", cause)
    with pytest.raises(_AudioExportError):
        processing._denoise_vocals_step(input_wav, out_dir)


def _preset_wrapper(preset_dir, kind):
    if kind == "timeout":
        cause = subprocess.TimeoutExpired(["python", str(preset_dir)], 1800)
        err = RuntimeError(f"preset render in {preset_dir} timed out after 1800 s")
        err.__cause__ = cause
        return err
    if kind == "called":
        cause = subprocess.CalledProcessError(1, ["python", str(preset_dir)])
        err = RuntimeError(f"preset render in {preset_dir} failed: {cause}")
        err.__cause__ = cause
        return err
    if kind == "empty":
        return RuntimeError(f"preset render in {preset_dir} recorded no output")
    return ValueError(f"Audio file {preset_dir / 'clean.wav'} contains no audio frames")


@pytest.mark.parametrize("title", ["Cannot allocate memory", "O'Brien Cannot allocate memory", "Out of memory"])
@pytest.mark.parametrize("kind", ["timeout", "called", "empty", "invalid_audio"])
def test_preset_render_path_errors_do_not_fail_oom_named_tapes(tmp_path, monkeypatch, title, kind):
    preset_dir = tmp_path / f".temp_work_{title}" / "two_pass" / "preset_a"
    err = _preset_wrapper(preset_dir, kind)
    assert memory_guard.reraise_unrecoverable(err) is None
    monkeypatch.setattr(two_pass_group_presets, "_preset_render", Mock(side_effect=err))
    monkeypatch.setattr(two_pass_group_presets, "log_msg", Mock())
    group = SimpleNamespace(renders={}, strategies={})
    two_pass_group_presets.render_preset(group, Path("in.wav"), preset_dir.parent, "a", {"engine": "apl"})
    assert "a" not in group.renders


def test_preset_render_real_oom_still_fails_the_tape(tmp_path):
    preset_dir = tmp_path / ".temp_work_tape" / "two_pass" / "preset_a"
    direct = RuntimeError(f"preset render in {preset_dir} failed: DefaultCPUAllocator: not enough memory")
    with pytest.raises(RuntimeError):
        memory_guard.reraise_unrecoverable(direct)
    called = subprocess.CalledProcessError(1, ["python"], output="Unable to allocate 3.2 GiB")
    wrapped = RuntimeError(f"preset render in {preset_dir} failed: {called}")
    wrapped.__cause__ = called
    with pytest.raises(RuntimeError):
        memory_guard.reraise_unrecoverable(wrapped)
