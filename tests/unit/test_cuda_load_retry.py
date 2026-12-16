"""CUDA retry belongs to cold model loads only."""

import sys
from unittest.mock import Mock, call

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
    # The pre-retry implementation has no clock. Its tests must reach the load.
    monkeypatch.setattr(cache, "time", events, raising=False)
    monkeypatch.setattr(cache, "enabled", lambda: True)
    return events


def _get(load):
    return cache.get(("mel",), ("out", 1), load)


@pytest.mark.parametrize("message", ["CUDA out of memory", "torch.OutOfMemoryError: CUDA out of memory"])
def test_load_recovers(waits, message):
    """A wrapped GPU failure bypasses checkpoint purge and only the successful load is cached."""
    error = RuntimeError("checkpoint corrupt")
    error.__cause__ = RuntimeError(message)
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


def _assert_exhausted(load, waits):
    assert load.call_count == 21
    assert waits.free.call_count == waits.log.call_count == 20
    assert waits.sleep.call_args_list == [call(15)] * 20


def test_exhaustion(waits, monkeypatch):
    """Even uncached loads release memory and propagate the first failure after five minutes."""
    monkeypatch.setattr(cache, "enabled", lambda: False)
    errors = [RuntimeError("cudaErrorMemoryAllocation") for _ in range(21)]
    load = Mock(side_effect=errors)
    with pytest.raises(RuntimeError) as caught:
        _get(load)
    assert caught.value is errors[0]
    _assert_exhausted(load, waits)


def _mdxc_load(load, code=1):
    """Reproduce audio-separator 0.49.1's MDXCSeparator.load_model error boundary."""
    try:
        load()
    except RuntimeError:
        sys.exit(code)


def test_mdxc_recovers(waits):
    """The RoFormer reports the CUDA error through SystemExit.__context__."""
    load = Mock(side_effect=[RuntimeError("New implementation failed: CUDA error: out of memory; Legacy fallback failed: bad key"), None])
    purge = Mock()
    model = object()

    def build():
        oom_report.load_model_or_purge(lambda: _mdxc_load(load), "mel", purge, Mock())
        return model

    assert _get(build) is model
    assert load.call_count == 2
    purge.assert_not_called()
    waits.free.assert_called_once()
    waits.sleep.assert_called_once_with(15)


def test_mdxc_exhaustion(waits):
    """A persistent failure preserves the first exit status and the original CUDA diagnostic."""
    first = RuntimeError("CUDA out of memory. Tried to allocate 8 MiB")
    load = Mock(side_effect=[first] + [RuntimeError("CUDA out of memory") for _ in range(20)])
    with pytest.raises(SystemExit) as caught:
        _get(lambda: _mdxc_load(load))
    assert caught.value.code == 1
    assert caught.value.__context__ is first
    _assert_exhausted(load, waits)


@pytest.mark.parametrize(
    ("message", "code"),
    [("bad checkpoint", 1), ("CUDA out of memory", 0), ("CUDA out of memory", 2), ("CUDA: DefaultCPUAllocator: not enough memory", 1)],
)
def test_unrelated_exit_is_immediate(waits, message, code):
    load = Mock(side_effect=RuntimeError(message))
    with pytest.raises(SystemExit) as caught:
        _get(lambda: _mdxc_load(load, code))
    assert caught.value.code == code
    load.assert_called_once()
    waits.sleep.assert_not_called()


@pytest.mark.parametrize(
    "label",
    ["CUDA model load failed", "CUDA model load failed: DefaultCPUAllocator: not enough memory", "CUDA out of memory"],
)
def test_cuda_label_does_not_override_host_cause(waits, label):
    error = RuntimeError(label)
    error.__cause__ = RuntimeError("DefaultCPUAllocator: not enough memory")
    load = Mock(side_effect=error)
    purge = Mock()
    with pytest.raises(MemoryError) as caught:
        _get(lambda: oom_report.load_model_or_purge(load, "mel", purge, Mock()))
    assert caught.value.__cause__ is error
    load.assert_called_once()
    purge.assert_not_called()
    waits.free.assert_not_called()
    waits.sleep.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        MemoryError("host"),
        RuntimeError("CUDA driver error"),
        RuntimeError("CUDA loader: out of memory on CPU"),
        SystemExit(1),
        KeyboardInterrupt(),
    ],
)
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
