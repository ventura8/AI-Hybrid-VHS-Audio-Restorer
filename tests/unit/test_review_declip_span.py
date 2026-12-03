"""Review fixes: the chunked declip's need at its longest planned span, the commit-limit refusal, the reservation
outside the lock, the gap probe's retry and named causes, and the GPU warp's host reservation."""

import subprocess
import threading
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from modules import (
    audio_gaps,
    batch_free_memory,
    batch_jobs,
    cathar_declip_split,
    config,
    memory_guard,
    process_start,
    ram_reservations,
    sync,
    two_pass_concurrency,
)

HOUR = 3600.0


def test_the_chunked_need_follows_the_longest_planned_span(monkeypatch):
    """A tape with no safe cut declips whole channels: its need is the whole channel's, not a 5 min chunk's."""
    monkeypatch.setattr(config, "CATHAR_DECLIP_CHUNK_MINUTES", 5.0, raising=False)
    monkeypatch.setattr(batch_jobs, "physical_cores", lambda: 16)
    planned = batch_jobs.declip_chunked_need_gb(4 * HOUR, 2)
    assert planned == batch_jobs.declip_chunked_need_gb(4 * HOUR, 2, 300.0)
    whole_channel = batch_jobs.declip_chunked_need_gb(4 * HOUR, 2, 4 * HOUR)
    assert whole_channel == pytest.approx(batch_jobs.declip_whole_need_gb(4 * HOUR, 1.0, 2))
    assert whole_channel > 5 * planned
    assert batch_jobs.declip_chunked_need_gb(HOUR, 2, -1.0) == 0.0


def test_the_span_reaches_the_file_and_render_models(monkeypatch):
    """`file_ram_gb`, `declip_need_gb` and the concurrent render take the planned span; without one, nothing moves."""
    monkeypatch.setattr(config, "CATHAR_DECLIP_CHUNKED", True, raising=False)
    monkeypatch.setattr(config, "TWO_PASS_ENABLE", True, raising=False)
    monkeypatch.setattr(config, "TWO_PASS_CONCURRENT_CATHAR", True, raising=False)
    monkeypatch.setattr(batch_jobs, "presets_enabled", lambda: False)
    monkeypatch.setattr(batch_jobs, "physical_cores", lambda: 2)
    for mode in ("cathar", "auto"):
        assert batch_jobs.file_ram_gb(mode, 2 * HOUR, 2 * HOUR) > batch_jobs.file_ram_gb(mode, 2 * HOUR)
        assert batch_jobs.file_ram_gb(mode, 2 * HOUR, 300.0) == batch_jobs.file_ram_gb(mode, 2 * HOUR)
    assert batch_jobs.declip_need_gb(2 * HOUR, 2, 64.0, 2 * HOUR) > batch_jobs.declip_need_gb(2 * HOUR, 2, 64.0)


def test_the_commit_limit_is_read_on_windows(monkeypatch):
    """GetPerformanceInfo's CommitLimit, in GiB; only the ctypes call is mocked."""
    import ctypes

    def performance_info(pointer, _size):
        info = pointer._obj
        info.PageSize, info.PhysicalAvailable = 4096, 3 * 2**18
        info.CommitLimit, info.CommitTotal = 124 * 2**18, 90 * 2**18
        return 1

    monkeypatch.setattr(batch_free_memory.sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(psapi=SimpleNamespace(GetPerformanceInfo=performance_info)), raising=False)
    assert batch_free_memory.commit_limit_gb() == 124.0
    assert batch_free_memory.free_gb() == (3.0, 34.0)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(), raising=False)
    assert batch_free_memory.commit_limit_gb() is None


def test_the_commit_limit_elsewhere_is_ram_plus_swap(monkeypatch):
    import psutil

    monkeypatch.setattr(batch_free_memory.sys, "platform", "linux")
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=2 * 2**30, total=8 * 2**30))
    monkeypatch.setattr(psutil, "swap_memory", lambda: SimpleNamespace(free=1 * 2**30, total=4 * 2**30))
    assert batch_free_memory.commit_limit_gb() == 12.0
    assert batch_free_memory.free_gb() == (2.0, 3.0)


def test_a_part_past_the_commit_limit_fails_the_file(monkeypatch):
    """One part that cannot fit RAM plus the page file is refused, unrecoverably and naming why; within it, or with
    the limit unknown, it runs."""
    monkeypatch.setattr(batch_free_memory, "commit_limit_gb", lambda: 124.0)
    with pytest.raises(memory_guard.UnrecoverableOutOfMemory, match="commit limit") as raised:
        cathar_declip_split.refuse_past_commit(130.0, 4 * HOUR)
    assert memory_guard.is_unrecoverable_out_of_memory(raised.value)
    cathar_declip_split.refuse_past_commit(100.0, 4 * HOUR)
    monkeypatch.setattr(batch_free_memory, "commit_limit_gb", lambda: None)
    cathar_declip_split.refuse_past_commit(1e6, 4 * HOUR)


def test_the_longest_span_is_read_from_the_plan():
    assert cathar_declip_split.longest_span_s([(0, 100), (100, 400), (400, 450)], 100) == 3.0


def _patched_stage(monkeypatch, spans, seen):
    monkeypatch.setattr(cathar_declip_split, "_plan", lambda *_a: (spans, 1, 2))
    monkeypatch.setattr(cathar_declip_split, "_split", lambda *_a: None)
    monkeypatch.setattr(cathar_declip_split, "_merge", lambda *_a: None)
    monkeypatch.setattr(cathar_declip_split, "worker_count", lambda parts, need, ceiling: 2)
    monkeypatch.setattr(cathar_declip_split, "_run_parts", lambda *_a: seen.append(ram_reservations.held_gb()))


def test_the_chunked_declip_reserves_its_running_parts_at_the_longest_span(monkeypatch, tmp_path):
    """Two parts at once, each at the longest span's need, held while they run and given back after."""
    seen = []
    _patched_stage(monkeypatch, [(0, 300), (300, 7200)], seen)
    monkeypatch.setattr(batch_free_memory, "commit_limit_gb", lambda: None)
    cathar_declip_split.declip_channels([], tmp_path / "in.wav", tmp_path / "out.wav", chunk_s=300.0)
    expected = 2 * cathar_declip_split.part_need_gb(6900.0, 1.0)
    assert seen == [{threading.get_ident(): pytest.approx(expected)}]
    assert ram_reservations.held_gb() == {}


def test_the_chunked_declip_refuses_before_it_splits(monkeypatch, tmp_path):
    seen = []
    _patched_stage(monkeypatch, [(0, 4 * 3600)], seen)
    monkeypatch.setattr(batch_free_memory, "commit_limit_gb", lambda: 10.0)
    monkeypatch.setattr(cathar_declip_split, "_split", lambda *_a: pytest.fail("split after the refusal"))
    with pytest.raises(memory_guard.UnrecoverableOutOfMemory):
        cathar_declip_split.declip_channels([], tmp_path / "in.wav", tmp_path / "out.wav", chunk_s=300.0)
    assert not seen


def test_the_wait_is_logged_once_and_outside_the_lock(monkeypatch):
    """The machine is read and the wait logged without `_COND` held; the stage starts once the other one leaves."""
    monkeypatch.setattr(ram_reservations, "POLL_S", 0.01)
    monkeypatch.setattr(ram_reservations, "budget_gb", lambda: 40.0)
    monkeypatch.setattr(ram_reservations, "headroom_gb", lambda: (100.0, 100.0))
    other, held, lock_free = threading.Event(), threading.Event(), []

    def neural():
        with ram_reservations.reserved("neural", 31.0):
            held.set()
            other.wait()

    def log(_text, **_kw):
        lock_free.append(ram_reservations._COND.acquire(blocking=False))
        ram_reservations._COND.release()
        other.set()

    first = threading.Thread(target=neural)
    first.start()
    held.wait()
    with patch("modules.utils.log_msg", side_effect=log):
        with ram_reservations.reserved("cathar", 30.0):
            pass
    first.join()
    assert lock_free == [True]


def _done(code, stderr=b""):
    return subprocess.CompletedProcess([], code, stdout=b"ok", stderr=stderr)


def test_the_gap_probe_retries_a_start_failure(monkeypatch):
    """0xC0000142 is retried (`process_start.retrying`), and the retry's output is read."""
    monkeypatch.setattr(process_start, "nap", lambda *_a: True)
    monkeypatch.setattr(process_start, "wait_for_commit", lambda **_k: None)
    monkeypatch.setattr(process_start, "stopping", lambda: False)
    runs = iter([_done(process_start.DLL_INIT_FAILED), _done(0)])
    with patch.object(audio_gaps.subprocess, "run", side_effect=lambda *_a, **_k: next(runs)), patch.object(audio_gaps, "log_msg"):
        assert audio_gaps._run_probe(["ffprobe"]) == "ok"


def test_the_gap_probe_names_its_cause(monkeypatch):
    """The WARNING names a start failure that outlasted the retries, ffprobe's last stderr line, or the error."""
    monkeypatch.setattr(process_start, "nap", lambda *_a: True)
    monkeypatch.setattr(process_start, "wait_for_commit", lambda **_k: None)
    monkeypatch.setattr(process_start, "stopping", lambda: False)
    cases = [
        (dict(return_value=_done(process_start.DLL_INIT_FAILED)), "could not start (0xC0000142"),
        (dict(return_value=_done(1, b"first\nx.mkv: Invalid data\n")), "exited 1 (x.mkv: Invalid data)"),
        (dict(side_effect=OSError("gone")), "failed (OSError: gone)"),
    ]
    for kwargs, cause in cases:
        with patch.object(audio_gaps.subprocess, "run", **kwargs), patch.object(audio_gaps, "log_msg") as log:
            assert audio_gaps._run_probe(["ffprobe"]) is None
        assert cause in log.call_args.args[0] and "WARNING" in log.call_args.args[0]


def _float_wav(tmp_path):
    wav = tmp_path / "p.wav"
    sf.write(str(wav), np.zeros((1000, 2), dtype=np.float32), 8000, subtype="FLOAT")
    return wav


def test_the_gpu_warp_host_need_is_the_read_track_and_its_warp(tmp_path):
    """Two float32 copies of a float file; nothing for a file that cannot be read."""
    assert sync.gpu_warp_host_gb(_float_wav(tmp_path)) == pytest.approx(1000 * 2 * 8 / 2**30)
    assert sync.gpu_warp_host_gb(tmp_path / "missing.wav") == 0.0


def test_the_gpu_warp_reserves_its_host_copies(monkeypatch, tmp_path):
    """The track as read plus the float32 warp come out of the reservations while the warp runs."""
    wav = _float_wav(tmp_path)
    need = sync.gpu_warp_host_gb(wav)
    seen = []
    monkeypatch.setattr(sync, "_cuda_ready", lambda: True)

    def warp(*_args):
        seen.append(ram_reservations.held_gb())
        return True

    monkeypatch.setattr(sync, "_warp_whole_on_gpu", warp)
    assert sync._warp_on_gpu(wav, tmp_path / "o.wav", None)
    assert seen == [{threading.get_ident(): pytest.approx(need)}]
    assert ram_reservations.held_gb() == {}


def test_the_worker_pre_check_reads_the_available_memory_and_the_commit_headroom(monkeypatch):
    """`ram_fits` refuses a render the RAM available or the commit headroom cannot hold; an unknown reading admits."""
    monkeypatch.setattr(ram_reservations, "headroom_gb", lambda: (8.0, 100.0))
    assert two_pass_concurrency.ram_fits(0) and two_pass_concurrency.ram_fits(7.9)
    assert not two_pass_concurrency.ram_fits(8.1)
    monkeypatch.setattr(ram_reservations, "headroom_gb", lambda: (100.0, 6.0))
    assert two_pass_concurrency.ram_fits(5.9) and not two_pass_concurrency.ram_fits(7.0)
    monkeypatch.setattr(ram_reservations, "headroom_gb", lambda: (None, None))
    assert two_pass_concurrency.ram_fits(1000.0)
