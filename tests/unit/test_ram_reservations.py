"""The heavy stages' RAM reservations: the concurrent cathar render waits for the neural chunk, nothing else moves."""

import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

from modules import batch_jobs, cathar_declip_split, denoise_chunking, ram_reservations, two_pass_concurrency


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


def test_headroom_without_psutil():
    """No psutil: no reading; with it, commit at least the available RAM."""
    with patch.dict("sys.modules", {"psutil": None}):
        assert ram_reservations.headroom_gb() == (None, None)
    available, commit = ram_reservations.headroom_gb()
    assert 0 < available <= commit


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


def test_declip_room_takes_the_reserve_and_the_reservations(monkeypatch):
    """The declip's room is the available RAM less the reserve and the other stages' reservations."""
    monkeypatch.setattr(ram_reservations, "headroom_gb", lambda: (50.0, 90.0))
    monkeypatch.setattr(ram_reservations, "others_gb", lambda: 20.0)
    assert cathar_declip_split.declip_room_gb(64.0) == 50.0 - 6.4 - 20.0
    assert cathar_declip_split.declip_room_gb(None) == 50.0 - 5.0 - 20.0
    monkeypatch.setattr(ram_reservations, "headroom_gb", lambda: (None, None))
    assert cathar_declip_split.declip_room_gb(64.0) == 64.0


def test_a_long_group_chunks_beside_the_neural_chunk(tmp_path, monkeypatch):
    """A 1.2 h stereo group fits a 128 GiB machine whole, but not beside a 31 GiB neural reservation on 60 free."""
    source = tmp_path / "group.wav"
    _write(source, 1.0)
    group = SimpleNamespace(frames=int(1.2 * 3600 * 8000), samplerate=8000, channels=2)
    monkeypatch.setattr(cathar_declip_split, "total_ram_gb", lambda: 128.0)
    monkeypatch.setattr(cathar_declip_split.sf, "info", lambda _path: group)
    monkeypatch.setattr(ram_reservations, "headroom_gb", lambda: (100.0, 150.0))
    monkeypatch.setattr(ram_reservations, "others_gb", lambda: 0.0)
    assert not cathar_declip_split.needs_chunks(source)
    monkeypatch.setattr(ram_reservations, "headroom_gb", lambda: (60.0, 100.0))
    monkeypatch.setattr(ram_reservations, "others_gb", lambda: 31.0)
    with patch.object(cathar_declip_split, "log_msg") as log:
        assert cathar_declip_split.needs_chunks(source)
    assert "may take now" in log.call_args[0][0]


def test_the_slope_is_the_measured_long_tape():
    """50.17 GB of summed RSS (46.7 GiB) on a 65.4 min stereo tape, 42.9 GiB per hour, with a margin."""
    measured = 50.17e9 / 2**30 / (65.4304 / 60)
    assert 42.5 < measured < 43.5 < batch_jobs.CATHAR_RAM_GB_PER_HOUR
    assert cathar_declip_split.PART_GB_PER_CHANNEL_HOUR == batch_jobs.CATHAR_RAM_GB_PER_HOUR / 2
