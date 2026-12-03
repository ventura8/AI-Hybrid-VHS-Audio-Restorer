"""Out-of-memory failures end the file in a batch child, and are left to the stage's fallback on a solo run."""

import subprocess

import pytest

from modules import memory_guard


class OutOfMemoryError(RuntimeError):
    """Named like torch's, which the guard recognises by name without importing torch."""


def _cathar_failure():
    try:
        raise subprocess.CalledProcessError(1, ["cathar"], output="memory allocation of 1393644672 bytes failed")
    except subprocess.CalledProcessError as cause:
        try:
            raise RuntimeError("Cathar Surface Noise Decrackle failed") from cause
        except RuntimeError as exc:
            return exc


@pytest.mark.parametrize(
    "exc",
    [
        MemoryError(),
        OutOfMemoryError("CUDA out of memory. Tried to allocate 282.00 MiB"),
        RuntimeError("[enforce fail at alloc_cpu.cpp:117] data. DefaultCPUAllocator: not enough memory"),
        ValueError("Unable to allocate 653. MiB for an array"),
        _cathar_failure(),
    ],
)
def test_recognises_every_allocator(exc):
    assert memory_guard.is_out_of_memory(exc)


@pytest.mark.parametrize("exc", [OSError("file not found"), RuntimeError("bad header"), ValueError("no frames")])
def test_other_failures_are_not_memory(exc):
    assert not memory_guard.is_out_of_memory(exc)


def test_reraises_only_inside_a_batch_child(monkeypatch):
    exc = MemoryError("held by the other jobs")
    monkeypatch.delenv(memory_guard.BATCH_CHILD_ENV, raising=False)
    assert memory_guard.reraise_unrecoverable(exc) is None
    monkeypatch.setenv(memory_guard.BATCH_CHILD_ENV, "1")
    with pytest.raises(MemoryError):
        memory_guard.reraise_unrecoverable(exc)
    assert memory_guard.reraise_unrecoverable(OSError("unreadable")) is None


def test_a_stage_fails_the_file_in_a_batch_child(monkeypatch, tmp_path):
    """The depop's designed fallback holds on a solo run and gives way in a batch child."""
    from modules import impulse_repair

    wav = tmp_path / "a.wav"
    monkeypatch.setattr(impulse_repair, "_depop_file", lambda *_a, **_k: (_ for _ in ()).throw(MemoryError()))
    monkeypatch.delenv(memory_guard.BATCH_CHILD_ENV, raising=False)
    assert impulse_repair.depop(wav, tmp_path) is None
    monkeypatch.setenv(memory_guard.BATCH_CHILD_ENV, "1")
    with pytest.raises(MemoryError):
        impulse_repair.depop(wav, tmp_path)


def test_cathars_quiet_window_search_fails_the_file_in_a_batch_child(monkeypatch, tmp_path):
    """Solo, a failed search takes the print from the start; in a batch child the file fails instead."""
    from modules import cathar

    monkeypatch.setattr(cathar, "_read_mono_samples", lambda *_a: (_ for _ in ()).throw(MemoryError()))
    monkeypatch.delenv(memory_guard.BATCH_CHILD_ENV, raising=False)
    assert cathar._find_quiet_window(tmp_path / "a.wav", 0.75) == 0.0
    monkeypatch.setenv(memory_guard.BATCH_CHILD_ENV, "1")
    with pytest.raises(MemoryError):
        cathar._find_quiet_window(tmp_path / "a.wav", 0.75)


def test_a_vanished_work_file_fails_the_file_in_every_run(monkeypatch, tmp_path):
    """The 2026-11-29 cleanup: libsndfile could not open a preconditioned WAV its work folder lost."""
    gone = tmp_path / ".temp_work_tape" / "preconditioned_audio.wav"
    exc = RuntimeError(f"Error opening {str(gone)!r}: System error.")
    monkeypatch.delenv(memory_guard.BATCH_CHILD_ENV, raising=False)
    assert memory_guard.is_vanished_work_file(exc)
    with pytest.raises(RuntimeError):
        memory_guard.reraise_unrecoverable(exc)
    not_found = FileNotFoundError(2, "No such file", str(gone))
    with pytest.raises(FileNotFoundError):
        memory_guard.reraise_unrecoverable(not_found)


def test_a_missing_file_outside_a_work_directory_keeps_the_fallback(tmp_path):
    exc = RuntimeError(f"Error opening {str(tmp_path / 'models' / 'absent.onnx')!r}: System error.")
    assert not memory_guard.is_vanished_work_file(exc)
    assert memory_guard.reraise_unrecoverable(exc) is None


def test_a_work_file_that_still_exists_is_not_vanished(tmp_path):
    present = tmp_path / ".temp_work_tape" / "x.wav"
    present.parent.mkdir()
    present.write_bytes(b"")
    assert not memory_guard.is_vanished_work_file(RuntimeError(f"Error opening '{present}': Format not recognised."))


def test_a_double_quoted_path_with_an_apostrophe_is_read(tmp_path):
    gone = tmp_path / ".temp_work_O'Brien tape" / "x.wav"
    exc = RuntimeError(f"Error opening {str(gone)!r}: System error.")
    assert '"' in str(exc)
    assert memory_guard.is_vanished_work_file(exc)


def test_the_jobs_own_work_directory_gone_fails_any_failure(tmp_path):
    work = tmp_path / ".temp_work_tape"
    work.mkdir()
    with memory_guard.guarding(work):
        assert not memory_guard.is_vanished_work_file(RuntimeError("cathar exited 1"))
        work.rmdir()
        failure = RuntimeError("cathar exited 1")
        with pytest.raises(RuntimeError):
            memory_guard.reraise_unrecoverable(failure)
    assert memory_guard.reraise_unrecoverable(RuntimeError("cathar exited 1")) is None


def _probe_written(_input_wav, slice_wav, _duration_s):
    slice_wav.write_bytes(b"probe")
    return True


def _probe_lost(slice_wav, _output_json):
    slice_wav.unlink()
    raise subprocess.CalledProcessError(1, ["cathar", "noiseprint"])


def test_a_probe_lost_with_its_folder_still_there_fails_the_file(monkeypatch, tmp_path):
    """The cathar noise probe vanishing between its extraction and the print fails the file, not the print."""
    from modules import cathar

    work = tmp_path / ".temp_work_tape"
    work.mkdir()
    source = work / "pre.wav"
    source.write_bytes(b"")
    monkeypatch.setattr(cathar, "_noiseprint_extractor", lambda *_a: _probe_written)
    monkeypatch.setattr(cathar, "_execute_noiseprint", _probe_lost)
    with pytest.raises(FileNotFoundError):
        cathar._cathar_noiseprint_step(source, work)


def test_a_probe_failure_with_every_file_present_keeps_the_fallback(monkeypatch, tmp_path):
    from modules import cathar

    work = tmp_path / ".temp_work_tape"
    work.mkdir()
    source = work / "pre.wav"
    source.write_bytes(b"")
    failure = subprocess.CalledProcessError(1, ["cathar", "noiseprint"])
    monkeypatch.setattr(cathar, "_noiseprint_extractor", lambda *_a: _probe_written)
    monkeypatch.setattr(cathar, "_execute_noiseprint", lambda *_a: (_ for _ in ()).throw(failure))
    assert cathar._cathar_noiseprint_step(source, work) is None


def test_a_source_lost_before_the_probe_fails_the_file(monkeypatch, tmp_path):
    from modules import cathar

    work = tmp_path / ".temp_work_tape"
    work.mkdir()
    failure = subprocess.CalledProcessError(1, ["ffmpeg"])
    monkeypatch.setattr(cathar, "_noiseprint_extractor", lambda *_a: lambda *_b: (_ for _ in ()).throw(failure))
    with pytest.raises(subprocess.CalledProcessError):
        cathar._cathar_noiseprint_step(work / "pre.wav", work)
