"""What the ear pick's memos (`modules/ear/judge_memo.py`) do when two threads want the same key."""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from modules.ear import judge_memo

WAIT_S = 30


@pytest.fixture(autouse=True)
def empty_memos():
    judge_memo.clear()
    yield
    judge_memo.clear()


class _Waiter(threading.Event):
    """An Event that says when a second caller has started to wait on it."""

    def __init__(self):
        super().__init__()
        self.reached = threading.Event()

    def wait(self, timeout=None):
        self.reached.set()
        return super().wait(WAIT_S if timeout is None else timeout)


def _second_caller_waits(monkeypatch, compute):
    """Runs `cached("k", compute)` while `cached("k", ...)` of this thread is still computing; both results."""
    waiter = _Waiter()
    monkeypatch.setattr(judge_memo, "threading", SimpleNamespace(Event=lambda: waiter))
    with ThreadPoolExecutor(1) as pool:

        def first():
            pending.append(pool.submit(judge_memo.cached, "k", compute))
            assert waiter.reached.wait(WAIT_S)
            return "first"

        pending = []
        return judge_memo.cached("k", first), pending[0].result(WAIT_S)


def test_a_second_caller_waits_and_takes_the_running_compute(monkeypatch):
    second = []
    assert _second_caller_waits(monkeypatch, lambda: second.append(1)) == ("first", "first")
    assert not second


def test_a_waiter_computes_itself_when_the_value_was_not_kept(monkeypatch):
    """The first compute's value can be evicted (here: never kept) before the waiter reads it."""
    monkeypatch.setattr(judge_memo, "CACHE_ENTRIES", 0)
    assert _second_caller_waits(monkeypatch, lambda: "own") == ("first", "own")


def test_a_failed_compute_releases_its_key():
    with pytest.raises(ZeroDivisionError):
        judge_memo.cached("k", lambda: 1 / 0)
    assert judge_memo.cached("k", lambda: "again") == "again"


def test_the_oldest_cached_value_goes_first(monkeypatch):
    monkeypatch.setattr(judge_memo, "CACHE_ENTRIES", 2)
    for key in ("a", "b", "a", "c"):
        judge_memo.cached(key, key.upper)
    assert list(judge_memo._CACHE) == ["a", "c"]


@pytest.mark.parametrize("store", ["cached", "verdict"])
def test_a_value_stored_meanwhile_is_kept(store):
    """A compute that finds its key already stored returns the stored value, not its own."""

    def compute():
        if store == "cached":
            judge_memo._cache_put("k", "stored first")
        else:
            judge_memo._store(judge_memo._VERDICT, "k", "stored first")
        return "late"

    assert getattr(judge_memo, store)("k", compute) == "stored first"
