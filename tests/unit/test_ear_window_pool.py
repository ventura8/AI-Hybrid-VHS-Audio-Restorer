"""The ear's window pool (`modules/ear/window_pool.py`): the serial floats, or None for the caller to read itself."""

from concurrent.futures.process import BrokenProcessPool

import numpy as np
import pytest
import soundfile as sf

from modules import two_pass_concurrency, two_pass_parallel, utils
from modules.ear import defect_residual, hiss_floor, judge, judge_memo, window_pool

RATE = 16000


def _total(pieces, extra):
    return float(sum(piece.sum() for piece in pieces)) + extra


class _HerePool:
    """A pool that runs its jobs here."""

    def map(self, function, tasks, chunksize=1):
        del chunksize
        return map(function, tasks)

    def shutdown(self, cancel_futures=False):
        self.closed = cancel_futures


@pytest.fixture(name="here")
def _here(monkeypatch):
    pool = _HerePool()
    monkeypatch.setattr(window_pool, "_started", lambda: pool)
    monkeypatch.setattr(window_pool, "MIN_JOBS", 1)
    return pool


def _mapped(tmp_path, count=100):
    array = judge.Scratch(tmp_path).allocate(count, np.float32)
    array[:] = np.arange(count)
    return array


def test_a_file_span_reads_the_view_it_was_made_from(tmp_path):
    array = _mapped(tmp_path)
    view = array[10:][5:60]
    span = window_pool.file_span(view)
    np.testing.assert_array_equal(span.read(3, 9), view[3:9])
    assert (span.offset, span.length) == (60, 55)


def test_only_a_plain_run_of_a_file_has_a_span(tmp_path):
    array = _mapped(tmp_path)
    spans = [window_pool.file_span(found) for found in (np.zeros(4), array[::2], array.reshape(10, 10), array[:0])]
    assert spans == [None] * 4


def test_jobs_come_back_in_order_and_the_pool_closes_with_the_run(tmp_path, here):
    array = _mapped(tmp_path)
    jobs = [(0, 2, 0.5), (2, 4, 0.0)]
    with window_pool.session():
        assert window_pool.run(_total, [array, array], jobs) == [2.5, 10.0]
        assert window_pool.run(_total, [np.zeros(9)], jobs) is None
    assert here.closed
    assert window_pool.run(_total, [array], jobs) is None


def test_few_jobs_or_a_worker_read_their_own_windows(tmp_path, monkeypatch, here):
    del here
    array = _mapped(tmp_path)
    with window_pool.session():
        monkeypatch.setattr(window_pool, "MIN_JOBS", 2)
        assert window_pool.run(_total, [array], [(0, 2, 0.0)]) is None
        monkeypatch.setattr(window_pool.multiprocessing, "parent_process", lambda: object())
        assert window_pool.run(_total, [array], [(0, 2, 0.0)] * 2) is None


def test_a_broken_pool_is_not_used_again(tmp_path, monkeypatch, here):
    lines = []
    monkeypatch.setattr(utils, "log_msg", lines.append)

    def broken(*_args, **_kwargs):
        raise BrokenProcessPool("a worker was killed")

    monkeypatch.setattr(here, "map", broken, raising=False)
    array = _mapped(tmp_path)
    with window_pool.session():
        assert window_pool.run(_total, [array], [(0, 2, 0.0)]) is None
        monkeypatch.delattr(here, "map")
        assert window_pool.run(_total, [array], [(0, 2, 0.0)]) is None
    assert len(lines) == 1
    assert "BrokenProcessPool" in lines[0]


def test_the_workers_follow_the_free_ram_and_the_switch(monkeypatch):
    monkeypatch.setattr(window_pool.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(two_pass_parallel, "enabled", lambda: True)
    monkeypatch.setattr(two_pass_concurrency, "ram_fits", lambda need: need <= 3 * window_pool.WORKER_RAM_GB)
    assert window_pool._workers() == 3
    monkeypatch.setattr(two_pass_parallel, "enabled", lambda: False)
    assert window_pool._workers() == 1


def test_without_ram_for_two_workers_the_run_has_no_pool(tmp_path, monkeypatch):
    monkeypatch.setattr(window_pool, "MIN_JOBS", 1)
    monkeypatch.setattr(window_pool, "_workers", lambda: 1)
    with window_pool.session():
        assert window_pool.run(_total, [_mapped(tmp_path)], [(0, 2, 0.0)]) is None
        assert window_pool._STATE["refused"]


def test_the_pool_starts_its_workers_at_the_parents_level(monkeypatch):
    started = {}
    monkeypatch.setattr(window_pool, "_workers", lambda: 2)
    monkeypatch.setattr(window_pool, "ProcessPoolExecutor", lambda **kwargs: started.update(kwargs))
    window_pool._started()
    assert (started["max_workers"], started["initargs"]) == (2, (hiss_floor.L_CRIT_DB,))


def test_a_worker_takes_the_level_and_stops_with_its_parent(monkeypatch):
    stopped = []
    monkeypatch.setattr(hiss_floor, "L_CRIT_DB", 75.0)
    monkeypatch.setattr(window_pool.threading, "Thread", lambda target, daemon: type("T", (), {"start": staticmethod(target)}))
    monkeypatch.setattr(window_pool.os, "_exit", stopped.append)
    window_pool._start_worker(86.8)
    parent = type("P", (), {"join": staticmethod(lambda: None)})
    monkeypatch.setattr(window_pool.multiprocessing, "parent_process", lambda: parent)
    window_pool._start_worker(86.8)
    assert (hiss_floor.L_CRIT_DB, stopped) == (86.8, [1])


def _pair(tmp_path):
    rng = np.random.default_rng(3)
    seconds = np.arange(40 * RATE) / RATE
    voice = 0.2 * np.sin(2 * np.pi * 220 * seconds) * (np.sin(2 * np.pi * 0.7 * seconds) > 0)
    source = voice + 0.01 * rng.standard_normal(len(seconds))
    source[5 * RATE] += 0.6
    output = voice + 0.002 * rng.standard_normal(len(seconds))
    output[[7 * RATE, 23 * RATE]] += 0.6
    paths = tmp_path / "source.wav", tmp_path / "output.wav"
    for path, signal in zip(paths, (source, output)):
        sf.write(str(path), signal.astype(np.float32), RATE, subtype="FLOAT")
    return paths


def test_a_verdict_and_a_residual_are_the_serial_ones(tmp_path, here):
    del here
    source, output = _pair(tmp_path)
    event = {"type": "click", "start": 5 * RATE, "end": 5 * RATE + 1, "channel": 0, "severity": 50.0, "meta": {}}
    found = {"version": 2, "sample_rate": RATE, "events": [event]}
    serial = judge.judge(source, output), defect_residual.read(source, output, found)
    judge_memo.clear()
    with window_pool.session():
        pooled = judge.judge(source, output), defect_residual.read(source, output, found)
    judge_memo.clear()
    assert repr(pooled) == repr(serial)
    assert serial[1].outside_clicks >= 2


def test_outputs_with_the_same_bytes_are_scored_once(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(defect_residual, "read", lambda _source, path, _map: calls.append(path) or path)
    files = {name: tmp_path / name for name in ("incumbent", "copy", "other")}
    for path, text in zip(files.values(), ("same", "same", "other")):
        path.write_text(text, encoding="utf-8")
    found = {"version": 2, "sample_rate": RATE, "events": []}
    scores = defect_residual.read_many("source.wav", files, found)
    assert (list(scores), len(calls), scores["copy"], defect_residual.read_many("source.wav", files, None)["other"]) == (
        list(files),
        2,
        scores["incumbent"],
        defect_residual.empty(),
    )
