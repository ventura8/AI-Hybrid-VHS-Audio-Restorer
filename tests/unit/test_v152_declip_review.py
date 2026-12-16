"""Opt-in declip decisions and threshold protections from the v1.5.2 review."""

import errno
import shutil
import subprocess
from concurrent.futures import Future
from unittest.mock import Mock

import numpy as np
import psutil
import pytest
import soundfile as sf

from modules import (
    analog_clip,
    audio_gaps,
    auto_scanner,
    cathar,
    cathar_declip_confined,
    cathar_declip_split,
    cathar_spans,
    clip_native,
    config,
    declip_first,
    declip_threshold,
    memory_guard,
    process_start,
    wav_blocks,
)
from tests.unit import cathar_repair_apl_audio as shared


def _short_second_read(monkeypatch, path):
    """Keep the real header and leave one slot of the second read unfilled, even with a preallocated buffer."""
    read = sf.SoundFile.read

    def short(handle, frames=-1, *args, **kwargs):
        if str(handle.name) == str(path) and handle.tell() == 4:
            frames -= 1
        return read(handle, frames, *args, **kwargs)

    monkeypatch.setattr(sf.SoundFile, "read", short)


def test_confined_rejects_short_read_before_splicing(tmp_path, monkeypatch):
    source, repaired = tmp_path / "source.wav", tmp_path / "repaired.wav"
    sf.write(source, np.ones((10, 2)), 8000, subtype="FLOAT")
    sf.write(repaired, np.zeros((7, 2)), 8000, subtype="FLOAT")
    monkeypatch.setattr(wav_blocks, "BLOCK", 4)
    _short_second_read(monkeypatch, repaired)
    with sf.SoundFile(source, "r+") as audio, pytest.raises(ValueError, match="short read"):
        cathar_declip_confined._splice_chunk(audio, repaired, 2, 9, 0.95)
    expected = np.ones((10, 2))
    expected[2:6] = 0
    np.testing.assert_array_equal(sf.read(source)[0], expected)


def test_split_rejects_short_read_before_interleaving(tmp_path, monkeypatch):
    parts = [tmp_path / "left.wav", tmp_path / "right.wav"]
    for channel, part in enumerate(parts):
        sf.write(part, np.full(7, channel, dtype=np.float32), 8000, subtype="FLOAT")
    target = tmp_path / "merged.wav"
    monkeypatch.setattr(cathar_declip_split, "BLOCK", 4)
    _short_second_read(monkeypatch, parts[1])
    with pytest.raises(ValueError, match="short read"):
        cathar_declip_split._merge(parts, 2, 8000, target, [(0, 7)])
    np.testing.assert_array_equal(sf.read(target)[0], np.tile([0, 1], (4, 1)))


def test_split_and_confined_keep_valid_partial_blocks(tmp_path, monkeypatch):
    channels = [tmp_path / "left.wav", tmp_path / "right.wav"]
    merged, target = tmp_path / "merged.wav", tmp_path / "target.wav"
    values = np.arange(14, dtype=np.float32).reshape(7, 2) / 16
    for channel, part in enumerate(channels):
        sf.write(part, values[:, channel], 8000, subtype="FLOAT")
    monkeypatch.setattr(cathar_declip_split, "BLOCK", 4)
    monkeypatch.setattr(wav_blocks, "BLOCK", 4)
    cathar_declip_split._merge(channels, 2, 8000, merged, [(0, 7)])
    np.testing.assert_array_equal(sf.read(merged)[0], values)
    original = np.ones((9, 2), dtype=np.float32)
    original[1:8:2, 0] = 0.25
    sf.write(target, original, 8000, subtype="FLOAT")
    with sf.SoundFile(target, "r+") as audio:
        cathar_declip_confined._splice_chunk(audio, merged, 1, 8, 0.95)
    original[1:8, 1] = values[:, 1]
    original[2:8:2, 0] = values[1::2, 0]
    np.testing.assert_array_equal(sf.read(target)[0], original)


@pytest.mark.parametrize("late", [False, True])
def test_worker_oom_takes_priority_even_during_shutdown(monkeypatch, late):
    first, sibling, cancelled = Future(), Future(), Future()
    first.set_exception(RuntimeError("ordinary failure"))
    cancelled.cancel()
    failed = [first]
    if not late:
        sibling.set_exception(MemoryError())
        failed.append(sibling)

    def stop(pending, _parts):
        for future in pending:
            future.set_exception(MemoryError())

    monkeypatch.setattr(cathar_declip_split, "wait", lambda *_args, **_kwargs: (failed, [sibling] if late else []))
    monkeypatch.setattr(cathar_declip_split, "_stop", stop)
    with pytest.raises(MemoryError):
        cathar_declip_split._settle([first, sibling, cancelled], [])


def test_nonresource_worker_failure_keeps_its_original_exception(monkeypatch):
    sibling, failed = Future(), Future()
    original = RuntimeError("ordinary failure")
    failed.set_exception(original)

    def stop(pending, _parts):
        assert pending == {sibling}
        sibling.set_exception(RuntimeError("stopped by sibling shutdown"))

    monkeypatch.setattr(cathar_declip_split, "_stop", stop)
    with pytest.raises(RuntimeError, match="ordinary failure") as error:
        cathar_declip_split._settle([sibling, failed], [])
    assert error.value is original
    assert not memory_guard.is_out_of_memory(error.value)


@pytest.mark.parametrize("message", ["Invalid data", "Out of Memory.mkv: Invalid data", "Cannot read 'Out of Memory.mkv'"])
def test_stream_selection_ignores_allocation_words_in_filename(monkeypatch, message):
    result = subprocess.CompletedProcess(["probe"], 1, stdout=b"", stderr=message.encode())
    warn = Mock()
    monkeypatch.setattr(audio_gaps, "_warn", warn)
    monkeypatch.setattr(audio_gaps.subprocess, "run", Mock(return_value=result))
    assert audio_gaps.default_audio_stream("Out of Memory.mkv") is None
    warn.assert_called_once_with(f"exited 1 ({message})")


@pytest.mark.parametrize(
    "source, message", [("source", b"Out of memory"), ("Out of Memory.mkv", b"Out of Memory.mkv: Cannot allocate memory")]
)
def test_stream_selection_stderr_allocation_failure_is_fatal(monkeypatch, source, message):
    result = subprocess.CompletedProcess(["probe"], 1, stdout=b"", stderr=message)
    monkeypatch.setattr(audio_gaps.subprocess, "run", Mock(return_value=result))
    with pytest.raises(subprocess.CalledProcessError):
        audio_gaps.default_audio_stream(source)


@pytest.mark.parametrize("stdout", [b"", b"2,1,1\n"])
def test_stream_selection_checks_allocation_stderr_on_success(monkeypatch, stdout):
    result = subprocess.CompletedProcess(["probe"], 0, stdout=stdout, stderr=b"Out of memory")
    monkeypatch.setattr(audio_gaps.subprocess, "run", Mock(return_value=result))
    with pytest.raises(MemoryError, match="Out of memory"):
        audio_gaps.default_audio_stream("source")


def test_available_ram_propagates_allocation_failure(monkeypatch):
    error = OSError(errno.ENOMEM, "")
    monkeypatch.setattr(psutil, "virtual_memory", Mock(side_effect=error))
    with pytest.raises(OSError) as caught:
        cathar_declip_split.available_ram_gb()
    assert caught.value is error


def test_available_ram_stays_unknown_for_an_ordinary_os_error(monkeypatch):
    monkeypatch.setattr(psutil, "virtual_memory", Mock(side_effect=OSError("unavailable")))
    assert cathar_declip_split.available_ram_gb() is None


@pytest.mark.parametrize("kind", ["cause", "context", "commit"])
def test_resource_failure_survives_deep_wrapping(monkeypatch, kind):
    monkeypatch.setattr(process_start, "_file", [])
    error = OSError(errno.ENOMEM, "")
    if kind == "commit":
        error = OSError("commit exhausted")
        error.winerror = process_start.COMMITMENT_LIMIT
    for _ in range(8):
        wrapper = RuntimeError("stage failed")
        setattr(wrapper, "__context__" if kind == "context" else "__cause__", error)
        error = wrapper
    with pytest.raises(RuntimeError, match="stage failed"):
        memory_guard.reraise_unrecoverable(error)


def test_exception_cycle_stops_at_first_repeated_error():
    first, second = RuntimeError("first"), RuntimeError("second")
    first.__cause__, second.__cause__ = second, first
    assert list(memory_guard._chain(first)) == [first, second]
    assert not process_start.is_start_failure(first)


@pytest.mark.parametrize("probe", ["channel_count", "needs_chunks", "whole_file_reserved"])
@pytest.mark.parametrize("commit", [False, True])
def test_split_metadata_propagates_resource_errors(monkeypatch, probe, commit):
    error = OSError(errno.ENOMEM, "")
    if commit:
        error = OSError("commit exhausted")
        error.winerror = process_start.COMMITMENT_LIMIT
    monkeypatch.setattr(process_start, "_file", [])
    monkeypatch.setattr(sf, "info", Mock(side_effect=error))
    args = (Mock(), "source") if probe == "whole_file_reserved" else ("source",)
    with pytest.raises(OSError) as caught:
        getattr(cathar_declip_split, probe)(*args)
    assert caught.value is error
    assert bool(process_start._file) is commit


def test_clip_event_cannot_enable_a_disabled_stage(monkeypatch):
    monkeypatch.setattr(cathar, "CATHAR_ENABLE_DECLIP", False)
    monkeypatch.setattr(cathar, "CATHAR_DECLIP_MODE", "detected")
    monkeypatch.setattr(config, "TWO_PASS_DEFECT_REPAIR", True)
    events = shared.defect_map(shared.event("clip", 100, 120))
    with cathar_spans.active(events):
        assert cathar_spans.mode("declip") == cathar_spans.EVENTS
        assert not cathar._declip_now({})
    assert not declip_first._cathar_declips({"defect_map": events})


def test_fixed_fallback_must_clear_the_peak_as_float32():
    peak = np.float32(0.95)
    threshold = declip_threshold.channel_threshold(((float(peak), []), (0.4, [])), 0.95)
    assert np.float32(threshold) > peak


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan])
def test_nonfinite_sample_does_not_hide_the_other_channels_plateau(tmp_path, bad):
    source = tmp_path / "nonfinite.wav"
    clean = np.tile([0.1, 0.7, 0.7, 0.7, 0.2], 5)
    other = np.zeros_like(clean)
    other[4] = bad
    sf.write(source, np.column_stack((other, clean)), 8000, subtype="FLOAT")
    assert declip_threshold.channel_thresholds(source) == [config.CATHAR_DECLIP_THRESHOLD, pytest.approx(0.7, abs=1e-6)]


@pytest.mark.parametrize("bad, sign", [(np.inf, 1), (-np.inf, -1), (np.nan, 1)])
def test_nonfinite_edge_keeps_all_three_plateaus_on_its_own_channel(tmp_path, bad, sign):
    source = tmp_path / "edge.wav"
    samples = sign * np.tile([0.1, 0.75, 0.75, 0.75, 0.2], 3)
    samples[5] = bad
    sf.write(source, samples, 8000, subtype="FLOAT")
    assert declip_threshold.channel_thresholds(source) == [declip_threshold.threshold_for(0.75)]


def test_unsteady_single_bin_rails_fall_back_to_count(monkeypatch):
    monkeypatch.setattr(config, "DECLIP_VERDICT", "analog")
    rng = np.random.default_rng(42)
    rows = np.zeros((32, 1024))
    for index, row in enumerate(rows):
        pairs = 128 if index % 2 else 384
        row[:pairs], row[slice(pairs, 2 * pairs)] = 1.0, -1.0
        rng.shuffle(row)
    signal = rows.ravel()
    assert not analog_clip.coder_lowpass(signal, 48000)
    assert auto_scanner._clipping_verdicts(signal, 48000, None) == (True, True, {"clipping_verdict": "count"})


def test_quoted_false_keeps_confined_declip_off(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text('cathar_declip_confined: "false"\n', encoding="utf-8")
    monkeypatch.setattr(config, "_find_config_path", lambda: path)
    assert config.load_config()[0]["cathar_declip_confined"] is False


@pytest.mark.parametrize("parent", ["Out of Memory", ".temp_work_old"])
def test_stale_sidecar_for_missing_external_source_falls_back_to_count(tmp_path, monkeypatch, parent):
    original_dir = tmp_path / parent
    work_dir = original_dir / ".temp_work_Tape"
    work_dir.mkdir(parents=True)
    source = original_dir / "Tape.mkv"
    source.write_bytes(b"video")
    wav = work_dir / "extracted.wav"
    audio = np.ones(1200, dtype=np.float32)
    sf.write(wav, audio, 8000, subtype="FLOAT")
    monkeypatch.setattr(clip_native, "default_audio_stream", lambda _path: 2)
    monkeypatch.setattr(clip_native, "_VERDICTS", {})
    monkeypatch.setattr(config, "DECLIP_VERDICT", "plateau")
    clip_native.register(wav, source)

    archive_dir = tmp_path / "Archive"
    shutil.move(str(original_dir), str(archive_dir))
    moved_work = archive_dir / ".temp_work_Tape"
    moved_wav = moved_work / "extracted.wav"

    with memory_guard.guarding(moved_work):
        clip_native.on_resume(moved_wav, archive_dir / "Tape.mkv")
        assert clip_native.native_clipped(moved_wav) is None
        assert auto_scanner._clipping_verdicts(audio, 8000, None, wav_path=moved_wav) == (True, True, {"clipping_verdict": "count"})


@pytest.mark.parametrize(
    "exc, expected",
    [
        (FileNotFoundError(errno.ENOENT, "The system cannot find the path specified", r"D:\Out of Memory\Tape.mkv"), False),
        (RuntimeError(r"Error opening 'D:\Out of Memory\Tape.wav': System error."), False),
        (
            subprocess.CalledProcessError(1, ["ffprobe", r"D:\Out of Memory\Tape.mkv"], output=rb"Cannot open D:\Out of Memory\Tape.mkv."),
            False,
        ),
        (OSError(errno.ENOMEM, "", r"D:\Out of Memory\Tape.mkv"), True),
        (
            subprocess.CalledProcessError(
                1, ["ffprobe", r"D:\Out of Memory\Tape.mkv"], output=rb"D:\Out of Memory\Tape.mkv: Out of memory"
            ),
            True,
        ),
    ],
)
def test_memory_guard_ignores_filenames_while_keeping_real_oom(exc, expected):
    assert memory_guard.is_out_of_memory(exc) is expected
