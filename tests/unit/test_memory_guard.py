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
    assert memory_guard.reraise_in_batch(exc) is None
    monkeypatch.setenv(memory_guard.BATCH_CHILD_ENV, "1")
    with pytest.raises(MemoryError):
        memory_guard.reraise_in_batch(exc)
    assert memory_guard.reraise_in_batch(OSError("unreadable")) is None


def test_a_stage_fails_the_file_in_a_batch_child(monkeypatch, tmp_path):
    """The depop's designed fallback holds on a solo run and gives way in a batch child."""
    from modules import impulse_repair

    wav = tmp_path / "a.wav"
    monkeypatch.setattr(impulse_repair.sf, "read", lambda *_a, **_k: (_ for _ in ()).throw(MemoryError()))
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
