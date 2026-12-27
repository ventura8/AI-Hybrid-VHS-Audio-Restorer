"""One lazy pool per verified repair, and none inside another pool's worker."""

import numpy as np
import pytest

from modules import verified_pool, verified_repair

RATE = 8000


class _Pool:
    """An in-process stand-in that counts what a real pool would start."""

    opened = []

    def __init__(self, max_workers):
        self.workers, self.waves, self.closed = max_workers, [], False
        self.opened.append(self)

    def map(self, function, jobs):
        self.waves.append(len(jobs))
        return map(function, jobs)

    def shutdown(self, **_kwargs):
        self.closed = True


@pytest.fixture(name="opened")
def _opened(monkeypatch):
    monkeypatch.setattr(_Pool, "opened", [])
    monkeypatch.setattr(verified_pool, "ProcessPoolExecutor", _Pool)
    monkeypatch.setattr(verified_pool.multiprocessing, "parent_process", lambda: None)
    return _Pool.opened


def test_only_the_first_large_wave_opens_the_pool_and_later_waves_share_it(opened):
    with verified_pool.Workers() as workers:
        results = [workers.map(str, range(size)) for size in (3, 8, 2, 1, 12)]
    assert results == [list(map(str, range(size))) for size in (3, 8, 2, 1, 12)]
    (pool,) = opened
    assert (pool.waves, pool.workers, pool.closed) == ([8, 2, 12], verified_pool.MAX_WORKERS, True)


def test_small_waves_never_open_a_pool(opened):
    with verified_pool.Workers() as workers:
        assert workers.map(abs, [-1] * 7) == [1] * 7
    assert not opened


def test_a_failed_job_closes_the_pool(opened):
    with pytest.raises(ZeroDivisionError), verified_pool.Workers() as workers:
        workers.map(lambda job: 1 / job, [0] * 8)
    assert opened[0].closed


def test_non_daemon_worker_does_not_spawn_nested_pool(monkeypatch):
    process = verified_pool.multiprocessing
    monkeypatch.setattr(process, "parent_process", lambda: None)
    assert verified_pool.parallel_ok(verified_pool.PARALLEL_MIN)
    monkeypatch.setattr(process, "parent_process", object)
    assert not verified_pool.parallel_ok(verified_pool.PARALLEL_MIN)


def test_one_repair_opens_one_pool_and_writes_the_samples_of_a_serial_one(opened, monkeypatch):
    time = np.arange(8 * RATE) / RATE
    audio = np.column_stack([0.2 * np.sin(2 * np.pi * 220 * time)] * 2).astype(np.float32)
    starts = range(3000, 60000, 5000)
    for start in starts:
        audio[slice(start, start + 3)] += 0.6
    events = [{"type": "click", "start": start, "end": start + 3, "channel": None, "severity": 30.0, "meta": {}} for start in starts]
    document = {"version": 2, "sample_rate": RATE, "events": events}
    monkeypatch.setattr(verified_repair.verified_window, "bounds", lambda event, *_: (event["start"] - 2000, event["end"] + 2000))
    pooled, kept = verified_repair.repair_array(audio, RATE, document)
    assert (len(opened), (kept >= len(events))) == (1, True)
    monkeypatch.setattr(verified_pool, "parallel_ok", lambda _count: False)
    serial, count = verified_repair.repair_array(audio, RATE, document)
    assert count == kept
    np.testing.assert_array_equal(pooled, serial)
