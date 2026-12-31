"""cathar's declip memory: the RAM estimate, the chunked fallback past the machine's RAM, and an out-of-memory
declip that fails the file instead of being skipped."""

from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from modules import batch_jobs, cathar, cathar_declip_split, memory_guard


def _long(tmp_path, channels=2):
    """A short tape; the estimate reads its length, the step never runs cathar on it."""
    path = tmp_path / "tape.wav"
    sf.write(str(path), np.zeros((2000, channels), dtype=np.float32), 1000, subtype="FLOAT")
    return path, None


def _workers(parts, need_gb, available):
    with patch.object(cathar_declip_split, "physical_cores", return_value=8):
        with patch.object(cathar_declip_split, "available_ram_gb", return_value=available):
            with patch.object(cathar_declip_split, "commit_headroom_gb", return_value=None):
                return cathar_declip_split.worker_count(parts, need_gb)


def test_worker_count_follows_cores_and_free_ram():
    assert _workers(20, 3.0, 10.0) == 3
    assert _workers(2, 3.0, 10.0) == 2
    assert _workers(20, 0.0, 10.0) == 8


def test_worker_count_falls_to_one_on_scarce_ram_and_to_the_cores_when_unknown():
    assert _workers(20, 3.0, 1.0) == 1
    assert _workers(20, 3.0, None) == 8


def test_available_ram_reads_psutil_and_gives_none_when_it_fails():
    assert cathar_declip_split.available_ram_gb() > 0
    with patch("psutil.virtual_memory", side_effect=OSError):
        assert cathar_declip_split.available_ram_gb() is None


def test_the_ram_estimate_follows_the_measured_slope():
    assert batch_jobs.CATHAR_RAM_GB_PER_HOUR == 45.0
    rate, hour = 44100, 3600 * 44100
    assert cathar_declip_split.part_need_gb(0, rate) == cathar_declip_split.PART_BASE_GB
    assert cathar_declip_split.part_need_gb(hour, rate) == pytest.approx(0.3 + 22.5)


def test_the_whole_file_estimate_puts_a_3_hour_tape_past_64_gb():
    rate, hour = 44100, 3600 * 44100
    assert cathar_declip_split.whole_need_gb(hour, rate, 2) == pytest.approx(0.3 + 45.0)
    # A 3 h stereo tape needs about 135 GB whole: past a 64 GB machine.
    assert cathar_declip_split.whole_need_gb(3 * hour, rate, 2) > 64


def test_the_split_never_runs_more_parts_than_the_whole_file_declip_s_ram_holds():
    rate = 44100
    frames = int(7.7 * 60 * rate)
    ceiling = cathar_declip_split.whole_need_gb(frames, rate, 2)
    part = cathar_declip_split.part_need_gb(frames // 8, rate)
    with patch.object(cathar_declip_split, "physical_cores", return_value=32):
        with patch.object(cathar_declip_split, "available_ram_gb", return_value=100.0):
            workers = cathar_declip_split.worker_count(16, part, ceiling)
    assert 1 <= workers < 16
    assert workers * part <= ceiling


def test_needs_chunks_keeps_the_whole_file_within_the_machine_s_ram(tmp_path):
    source, _audio = _long(tmp_path)
    with patch.object(cathar_declip_split, "total_ram_gb", return_value=64.0):
        assert not cathar_declip_split.needs_chunks(source)
    with patch.object(cathar_declip_split, "total_ram_gb", return_value=None):
        assert not cathar_declip_split.needs_chunks(source)


def test_needs_chunks_warns_past_the_machine_s_ram(tmp_path):
    source, _audio = _long(tmp_path)
    with patch.object(cathar_declip_split, "total_ram_gb", return_value=0.1), patch.object(cathar_declip_split, "log_msg") as log:
        assert cathar_declip_split.needs_chunks(source)
    assert log.call_args.kwargs["level"] == "WARNING"
    assert not cathar_declip_split.needs_chunks(tmp_path / "missing.wav")


def test_the_declip_step_chunks_a_tape_too_long_for_the_machine(tmp_path, monkeypatch):
    monkeypatch.setattr(cathar, "CATHAR_DECLIP_CONFINED", False)
    source, _audio = _long(tmp_path, channels=1)
    monkeypatch.setattr(cathar, "CATHAR_DECLIP_CHUNKED", False)
    monkeypatch.setattr(cathar_declip_split, "total_ram_gb", lambda: 0.1)
    with patch.object(cathar, "_run_cathar_step", return_value="out") as step:
        cathar._cathar_declip_step(source, tmp_path)
    runner = step.call_args.args[-1]
    assert runner.func is cathar._run_per_channel
    assert runner.keywords == {"chunk_s": cathar.CATHAR_DECLIP_CHUNK_MINUTES * 60.0, "threshold": 0.95}


def test_the_declip_step_chunks_a_mono_tape_when_switched_on(tmp_path, monkeypatch):
    monkeypatch.setattr(cathar, "CATHAR_DECLIP_CONFINED", False)
    source, _audio = _long(tmp_path, channels=1)
    monkeypatch.setattr(cathar, "CATHAR_DECLIP_CHUNKED", True)
    with patch.object(cathar, "_run_cathar_step", return_value="out") as step:
        cathar._cathar_declip_step(source, tmp_path)
    assert step.call_args.args[-1].func is cathar._run_per_channel


def test_a_declip_out_of_memory_fails_the_file_on_a_solo_run(tmp_path, monkeypatch):
    source, _audio = _long(tmp_path)
    monkeypatch.delenv(memory_guard.BATCH_CHILD_ENV, raising=False)
    failure = RuntimeError("Cathar Peak Saturation Declip failed: memory allocation of 123 bytes failed")
    with patch.object(cathar, "_run_cathar_step", side_effect=failure):
        with pytest.raises(memory_guard.UnrecoverableOutOfMemory) as caught:
            cathar._cathar_declip_step(source, tmp_path)
    assert caught.value.__cause__ is failure
    wrapped = _wrapped(caught.value)
    with pytest.raises(RuntimeError, match="two-pass group render failed"):
        memory_guard.reraise_unrecoverable(wrapped)


def _wrapped(inner):
    try:
        raise RuntimeError("two-pass group render failed") from inner
    except RuntimeError as outer:
        return outer


def test_another_declip_failure_is_raised_as_it_was(tmp_path):
    source, _audio = _long(tmp_path)
    with patch.object(cathar, "_run_cathar_step", side_effect=RuntimeError("bad input")):
        with pytest.raises(RuntimeError, match="bad input"):
            cathar._cathar_declip_step(source, tmp_path)


def test_a_child_s_unrecoverable_out_of_memory_passes_through_its_parent_s_message():
    child = RuntimeError(f"preset render failed: [Error] Processing failed: {memory_guard.UNRECOVERABLE_MARKER} cathar declip")
    assert memory_guard.is_unrecoverable_out_of_memory(child)
    with pytest.raises(RuntimeError):
        memory_guard.reraise_unrecoverable(child)
    assert not memory_guard.is_unrecoverable_out_of_memory(RuntimeError("other"))


def test_windows_paging_file_error_reads_as_out_of_memory():
    assert memory_guard.is_out_of_memory(OSError("The paging file is too small for this operation to complete. (os error 1455)"))
