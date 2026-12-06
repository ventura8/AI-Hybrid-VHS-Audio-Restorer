"""The heavy stages' RAM reservations: the concurrent cathar render waits for the neural chunk, nothing else moves."""

import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

from modules import batch_free_memory, batch_jobs, cathar_declip_split, config, denoise_chunking, ram_reservations, two_pass_concurrency


def _write(path, seconds, rate=8000, channels=2):
    """A silent float WAV of `seconds`."""
    sf.write(str(path), np.zeros((int(seconds * rate), channels), dtype=np.float32), rate, subtype="FLOAT")
    return path


def test_a_lone_stage_never_waits():
    """No other reservation, or no need: the stage starts."""
    assert ram_reservations.fits(10_000.0, 0.0)
    assert ram_reservations.fits(0.0, 10_000.0)


def test_two_stages_must_fit_the_budget_and_the_commit(monkeypatch):
    """Both peaks within the jobs' budget and the commit headroom, or the second waits."""
    monkeypatch.setattr(ram_reservations, "budget_gb", lambda: 57.6)
    monkeypatch.setattr(ram_reservations, "headroom_gb", lambda: (50.0, 100.0))
    assert ram_reservations.fits(20.0, 31.0)
    assert not ram_reservations.fits(30.0, 31.0)
    monkeypatch.setattr(ram_reservations, "headroom_gb", lambda: (5.0, 10.0))
    assert not ram_reservations.fits(20.0, 31.0)
    monkeypatch.setattr(ram_reservations, "headroom_gb", lambda: (None, None))
    monkeypatch.setattr(ram_reservations, "budget_gb", lambda: None)
    assert ram_reservations.fits(20.0, 31.0)


def test_budget_reads_the_machine(monkeypatch):
    """The budget is the batch's."""
    monkeypatch.setattr(batch_jobs, "total_ram_gb", lambda: 64.0)
    assert ram_reservations.budget_gb() == batch_jobs.ram_budget_gb({"ram_gb": 64.0})


def test_headroom_reads_the_batch_gate_s_reading(monkeypatch):
    """The headroom is `batch_free_memory.free_gb`'s, and (None, None) when the system cannot tell."""
    monkeypatch.setattr(batch_free_memory, "free_gb", lambda: (12.0, 30.0))
    assert ram_reservations.headroom_gb() == (12.0, 30.0)
    monkeypatch.setattr(batch_free_memory, "free_gb", lambda: None)
    assert ram_reservations.headroom_gb() == (None, None)


def test_headroom_on_windows_is_the_commit_limit_less_committed(monkeypatch):
    """On Windows the commit headroom is GetPerformanceInfo's CommitLimit - CommitTotal, not available plus free swap;
    only the ctypes call is mocked."""
    import ctypes

    def performance_info(pointer, _size):
        info = pointer._obj
        info.PageSize, info.PhysicalAvailable = 4096, 3 * 2**18
        info.CommitLimit, info.CommitTotal = 100 * 2**18, 90 * 2**18
        return 1

    monkeypatch.setattr(batch_free_memory.sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(psapi=SimpleNamespace(GetPerformanceInfo=performance_info)), raising=False)
    assert ram_reservations.headroom_gb() == (3.0, 10.0)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(psapi=SimpleNamespace(GetPerformanceInfo=lambda *_: 0)), raising=False)
    assert ram_reservations.headroom_gb() == (None, None)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(), raising=False)
    assert ram_reservations.headroom_gb() == (None, None)


def test_the_second_stage_waits_until_the_first_releases(monkeypatch):
    """The cathar render starts only after the neural chunk is given back."""
    monkeypatch.setattr(ram_reservations, "POLL_S", 0.01)
    monkeypatch.setattr(ram_reservations, "budget_gb", lambda: 40.0)
    monkeypatch.setattr(ram_reservations, "headroom_gb", lambda: (100.0, 100.0))
    order, held = [], threading.Event()

    def neural():
        with ram_reservations.reserved("neural", 31.0):
            held.set()
            time.sleep(0.2)
            order.append("neural done")

    first = threading.Thread(target=neural)
    first.start()
    held.wait()
    assert ram_reservations.others_gb() == 31.0
    with patch("modules.utils.log_msg") as log:
        with ram_reservations.reserved("cathar", 30.0):
            order.append("cathar starts")
    first.join()
    assert order == ["neural done", "cathar starts"]
    assert "waits" in log.call_args[0][0]
    assert ram_reservations.others_gb() == 0.0


def test_nested_reservations_of_one_thread_add_and_release():
    """One thread's reservations add up and come back."""
    with ram_reservations.reserved("a", 2.0):
        with ram_reservations.reserved("b", 3.0):
            assert ram_reservations.held_gb()[threading.get_ident()] == 5.0
        assert ram_reservations.held_gb()[threading.get_ident()] == 2.0
    assert threading.get_ident() not in ram_reservations.held_gb()


def test_the_worker_render_reserves_its_need(monkeypatch):
    """A queued cathar render holds its need while it runs and gives it back."""
    seen = []
    monkeypatch.setattr(two_pass_concurrency, "ram_fits", lambda need: True)
    worker = two_pass_concurrency.Worker()
    worker.submit("k", "", lambda: seen.append(ram_reservations.held_gb()) or "done", 12.0)
    assert worker.take("k").result() == "done"
    worker.close()
    assert list(seen[0].values()) == [12.0]
    assert not ram_reservations.held_gb()


def test_the_neural_reservation_is_one_chunk_or_the_file(tmp_path, monkeypatch):
    """The neural stage reserves one chunk's separator RAM, or the whole file's when shorter."""
    monkeypatch.setattr(denoise_chunking, "resolved_chunk_seconds", lambda: 60.0)
    short = _write(tmp_path / "short.wav", 36.0)
    long = _write(tmp_path / "long.wav", 120.0)
    assert denoise_chunking.reservation_gb(short) == denoise_chunking.HOST_GB_PER_HOUR * 0.01
    assert denoise_chunking.reservation_gb(long) == denoise_chunking.HOST_GB_PER_HOUR * 60.0 / 3600
    assert denoise_chunking.reservation_gb(tmp_path / "missing.wav") == 0.0


def _group(monkeypatch, hours, total_gb=128.0):
    """A stereo group of `hours` read through a patched `sf.info` on a `total_gb` machine."""
    group = SimpleNamespace(frames=int(hours * 3600 * 8000), samplerate=8000, channels=2)
    monkeypatch.setattr(cathar_declip_split, "total_ram_gb", lambda: total_gb)
    monkeypatch.setattr(cathar_declip_split.sf, "info", lambda _path: group)
    monkeypatch.setattr(config, "CATHAR_DECLIP_CHUNKED", False)


def test_the_declip_path_never_follows_the_free_ram(tmp_path, monkeypatch):
    """The same tape on the same machine takes the same path whatever is free now or reserved by others."""
    source = _write(tmp_path / "group.wav", 1.0)
    _group(monkeypatch, 1.2)
    paths = set()
    for free, others in ((100.0, 0.0), (60.0, 31.0), (2.0, 90.0), (None, 0.0)):
        monkeypatch.setattr(ram_reservations, "headroom_gb", lambda free=free: (free, free))
        monkeypatch.setattr(ram_reservations, "others_gb", lambda others=others: others)
        paths.add(cathar_declip_split.needs_chunks(source))
    assert paths == {False}


def test_a_group_past_the_machine_s_budget_chunks_with_a_warning(tmp_path, monkeypatch):
    """1.5 h of stereo needs 67.8 GiB, over a 64 GiB machine's 57.6 budget: chunked, logged."""
    source = _write(tmp_path / "group.wav", 1.0)
    _group(monkeypatch, 1.5, 64.0)
    with patch.object(cathar_declip_split, "log_msg") as log:
        assert cathar_declip_split.needs_chunks(source)
    assert "leaves to jobs" in log.call_args[0][0]
    assert cathar_declip_split.whole_fits(3600.0, 2, None)


def test_the_whole_file_declip_waits_for_its_reservation(tmp_path, monkeypatch):
    """The whole-file runner holds the declip's need while it runs, topped up over the thread's own reservation."""
    source = _write(tmp_path / "group.wav", 1.0)
    seen = []
    runner = cathar_declip_split.whole_file_reserved(lambda *args: seen.append(dict(ram_reservations.held_gb())), source)
    need = cathar_declip_split.whole_need_gb(8000, 8000, 2)
    runner()
    assert list(seen[-1].values()) == [need]
    with ram_reservations.reserved("render", 10.0):
        runner()
    assert list(seen[-1].values()) == [10.0]
    assert not ram_reservations.held_gb()
    cathar_declip_split.whole_file_reserved(lambda: seen.append("ran"), tmp_path / "missing.wav")()
    assert seen[-1] == "ran"


def test_a_reservation_is_never_subtracted_from_the_free_ram_it_already_took(monkeypatch):
    """Once the neural stage has allocated its reservation the free RAM read already lacks it: the fit compares the
    reservations with the budget and the need alone with the commit, so it is not counted twice."""
    monkeypatch.setattr(ram_reservations, "budget_gb", lambda: 57.6)
    monkeypatch.setattr(ram_reservations, "headroom_gb", lambda: (25.0, 25.0))
    assert ram_reservations.fits(20.0, 31.0)


def test_the_slope_is_the_measured_long_tape():
    """50.17 GB of summed RSS (46.7 GiB) on a 65.4 min stereo tape, 42.9 GiB per hour, with a margin."""
    measured = 50.17e9 / 2**30 / (65.4304 / 60)
    assert 42.5 < measured < 43.5 < batch_jobs.CATHAR_RAM_GB_PER_HOUR
    assert cathar_declip_split.PART_GB_PER_CHANNEL_HOUR == batch_jobs.CATHAR_RAM_GB_PER_HOUR / 2
