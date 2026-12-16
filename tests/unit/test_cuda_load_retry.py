"""CUDA retry belongs to cold model loads only."""

from unittest.mock import Mock

import pytest

from modules import oom_report
from modules import separator_cache as cache


@pytest.fixture
def waits(monkeypatch):
    """Observe cleanup, logging and sleep without touching CUDA or the clock."""
    events = Mock()
    monkeypatch.setattr(cache, "_ENTRIES", {})
    monkeypatch.setattr(cache, "_free_device_memory", events.free)
    monkeypatch.setattr(cache, "log_msg", events.log)
    monkeypatch.setattr(cache, "time", events)
    monkeypatch.setattr(cache, "enabled", lambda: True)
    return events


def _get(load):
    return cache.get(("mel",), ("out", 1), load)


def test_load_recovers(waits):
    """A wrapped GPU failure bypasses checkpoint purge and only the successful load is cached."""
    error = RuntimeError("checkpoint corrupt")
    error.__cause__ = RuntimeError("CUDA out of memory")
    load = Mock(side_effect=[error, None])
    purge = Mock()
    model = object()

    def build():
        oom_report.load_model_or_purge(load, "mel", purge, Mock())
        return model

    cache._ENTRIES[("old",)] = object()
    assert _get(build) is model
    assert cache.size() == 1
    purge.assert_not_called()
    waits.free.assert_called_once()
    waits.sleep.assert_called_once_with(15)
    waits.log.assert_called_once()


def test_exhaustion(waits, monkeypatch):
    """Even uncached loads release memory and propagate the first failure after five minutes."""
    monkeypatch.setattr(cache, "enabled", lambda: False)
    errors = [RuntimeError("cudaErrorMemoryAllocation") for _ in range(21)]
    load = Mock(side_effect=errors)
    with pytest.raises(RuntimeError) as caught:
        _get(load)
    assert caught.value is errors[0]
    load.assert_called_with()
    assert waits.free.call_count == waits.log.call_count == waits.sleep.call_count == 20
    assert sum(call.args[0] for call in waits.sleep.call_args_list) == 300


@pytest.mark.parametrize("error", [MemoryError("host"), RuntimeError("CUDA driver error")])
def test_other_failures(waits, error):
    """Other load failures propagate immediately."""
    with pytest.raises(type(error)) as caught:
        _get(Mock(side_effect=error))
    assert caught.value is error
    waits.sleep.assert_not_called()


def test_inference(waits):
    """Inference still discards the failed separator immediately."""
    model = Mock()
    model.separate.side_effect = RuntimeError("CUDA out of memory")
    with pytest.raises(RuntimeError, match="CUDA"):
        cache.separate(model, "input.wav")
    model.separate.assert_called_once()
    waits.sleep.assert_not_called()
