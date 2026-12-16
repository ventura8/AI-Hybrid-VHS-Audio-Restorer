"""CUDA retry belongs to cold model loads only."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

import modules.separator_cache as cache
from modules import oom_report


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


@pytest.mark.parametrize(
    "message",
    [
        "CUDA out of memory",
        "CUDA driver error: out of memory",
        "torch.OutOfMemoryError: CUDA out of memory",
        "CUDA out of memory. Unable to allocate 8 MiB on GPU 0.",
        "CUDA error: out of memory. Unable to allocate 1.25 GiB on CUDA:0.",
        "CUDA out of memory. Cannot allocate memory on GPU 0.",
    ],
)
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
    assert load.call_count == 2
    assert cache.size() == 1
    purge.assert_not_called()
    waits.free.assert_called_once()
    waits.sleep.assert_called_once_with(15)
    waits.log.assert_called_once()


@pytest.mark.parametrize(
    ("primary", "fallback"),
    [
        ("CUDA out of memory", "DefaultCPUAllocator: out of memory"),
        ("DefaultCPUAllocator: out of memory", "CUDA out of memory"),
        ("CUDA out of memory", "Host: not enough memory"),
        ("MemoryError", "CUDA out of memory"),
        ("CUDA out of memory", "MemoryError: allocation failed"),
        ("CUDA out of memory. Unable to allocate 8 MiB on GPU 0.", "Unable to allocate 3.2 GiB for an array"),
        ("Unable to allocate 8 MiB on CPU", "CUDA out of memory. Unable to allocate 8 MiB on GPU 0."),
    ],
)
def test_combined_load_reports_host_failure_without_purge(waits, primary, fallback):
    """A device-qualified allocation must never hide a second loader's host failure."""
    error = RuntimeError(f"New implementation failed: {primary}; Legacy fallback failed: {fallback}")
    load = Mock(side_effect=error)
    purge = Mock()
    with pytest.raises(MemoryError) as caught:
        _get(lambda: oom_report.load_model_or_purge(load, "mel", purge, Mock()))
    assert caught.value.__cause__ is error
    load.assert_called_once()
    purge.assert_not_called()
    waits.free.assert_not_called()
    waits.sleep.assert_not_called()


def _assert_exhausted(load, waits, *, discards=0):
    assert load.call_count == 21
    assert waits.free.call_count == 20 + discards
    assert waits.log.call_count == 20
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


@pytest.mark.parametrize(
    "message", ["New implementation failed: CUDA error: out of memory; Legacy fallback failed: bad key", "CUDA driver error: out of memory"]
)
def test_mdxc_recovers(waits, message):
    """The RoFormer reports the CUDA error through SystemExit.__context__."""
    load = Mock(side_effect=[RuntimeError(message), None])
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
    ("primary", "fallback"),
    [
        ("CUDA out of memory", "CUDA loader: out of memory on CPU"),
        ("CPU out of memory", "torch.OutOfMemoryError: CUDA error: out of memory"),
        ("CUDA out of memory", "DefaultCPUAllocator: out of memory"),
    ],
)
def test_mdxc_combined_host_failure_never_waits(waits, primary, fallback):
    error = RuntimeError(f"New implementation failed: {primary}; Legacy fallback failed: {fallback}")
    load = Mock(side_effect=error)
    with pytest.raises(SystemExit) as caught:
        _get(lambda: _mdxc_load(load))
    assert caught.value.__context__ is error
    load.assert_called_once()
    waits.free.assert_not_called()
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
    model = _get(Mock(return_value=Mock()))
    assert cache.size() == 1
    model.separate.side_effect = RuntimeError("CUDA out of memory")
    with pytest.raises(RuntimeError, match="CUDA"):
        cache.separate(model, "input.wav")
    model.separate.assert_called_once()
    assert cache.size() == 0
    waits.free.assert_called_once()
    waits.sleep.assert_not_called()


class _VR:
    """Mirror 0.49.1's load boundary, including the architecture argument."""

    def __init__(self, load):
        self.transfer = load
        self.inference = Mock(return_value=["clean.wav"])

    def _ensure_model_loaded(self, size):
        self.transfer(size)

    def separate(self, path):
        self._ensure_model_loaded(56817)
        return self.inference(path)


def _vr_separator(name, load):
    vr = _VR(load)
    separator = SimpleNamespace(model_instance=vr, model_filename=name, separate=Mock(side_effect=vr.separate))
    return cache.get((name,), ("out", 1), lambda: separator)


@pytest.mark.parametrize("name", ["UVR-DeNoise.pth", "UVR-DeNoise-Lite.pth"])
@pytest.mark.parametrize("cached", [True, False])
def test_vr_retries_only_the_transfer(waits, monkeypatch, name, cached):
    monkeypatch.setattr(cache, "enabled", lambda: cached)
    load = Mock(side_effect=[RuntimeError("CUDA out of memory"), None])
    model = _vr_separator(name, load)
    cache._ENTRIES[("old",)] = object()
    assert cache.separate(model, "input.wav") == ["clean.wav"]
    assert load.call_args_list == [call(56817), call(56817)]
    model.separate.assert_called_once_with("input.wav")
    model.model_instance.inference.assert_called_once_with("input.wav")
    assert "_ensure_model_loaded" not in vars(model.model_instance)
    assert cache._ENTRIES == ({(name,): model} if cached else {})
    waits.free.assert_called_once()
    waits.sleep.assert_called_once_with(15)


def test_vr_exhaustion(waits):
    errors = [RuntimeError("CUDA out of memory") for _ in range(21)]
    load = Mock(side_effect=errors)
    model = _vr_separator("UVR-DeNoise.pth", load)
    with pytest.raises(RuntimeError) as caught:
        cache.separate(model, "input.wav")
    assert caught.value is errors[0]
    _assert_exhausted(load, waits, discards=1)
    model.model_instance.inference.assert_not_called()
    assert cache.size() == 0


def test_vr_inference_after_recovery_is_never_retried(waits):
    load = Mock(side_effect=[RuntimeError("CUDA out of memory"), None])
    model = _vr_separator("UVR-DeNoise.pth", load)
    model.model_instance.inference.side_effect = RuntimeError("CUDA out of memory during inference")
    with pytest.raises(RuntimeError, match="during inference"):
        cache.separate(model, "input.wav")
    model.model_instance.inference.assert_called_once()
    waits.sleep.assert_called_once_with(15)
    assert waits.free.call_count == 2
    assert cache.size() == 0
