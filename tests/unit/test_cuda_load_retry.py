"""CUDA retry belongs to cold model loads only."""

import errno
import sys
from contextlib import nullcontext
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from modules import oom_report, processing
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


def _windows_error(code):
    error = OSError("localized")
    error.winerror = code
    return error


@pytest.mark.parametrize(
    "host",
    [
        OSError(errno.ENOMEM, "Cannot allocate memory"),
        OSError(errno.ENOMEM, "localized"),
        RuntimeError("Cannot allocate memory"),
        RuntimeError("CUDA loader: out of memory on CPU"),
        _windows_error(8),
        _windows_error(14),
    ],
)
def test_host_failure_precedes_cuda(waits, host):
    error = RuntimeError("CUDA out of memory")
    error.__cause__ = host
    load = Mock(side_effect=error)
    purge = Mock()
    with pytest.raises(MemoryError) as caught:
        _get(lambda: oom_report.load_model_or_purge(load, "mel", purge, Mock()))
    assert caught.value.__cause__ is error
    load.assert_called_once()
    purge.assert_not_called()
    waits.sleep.assert_not_called()


@pytest.fixture
def stem(monkeypatch):
    """Exercise both public stage callers and their normal fallback without files or hardware."""
    monkeypatch.setattr(processing, "log_msg", Mock())
    monkeypatch.setattr(processing, "_existing_denoised_output", Mock(return_value=None))
    monkeypatch.setattr(processing._denoise_chunking, "duration_needs_chunking", Mock(return_value=False))
    monkeypatch.setattr(processing._denoise_chunking, "reservation_gb", Mock(return_value=0))
    monkeypatch.setattr(processing._ram_reservations, "reserved", Mock(return_value=nullcontext()))
    load = Mock()
    monkeypatch.setattr(processing, "_loaded_separator", lambda *_: _get(load))
    return load


@pytest.mark.parametrize("stage", [processing._denoise_vocals_step, processing._denoise_background_step])
def test_stem_exhaustion_fails_the_file(waits, stem, stage):
    errors = [RuntimeError("CUDA out of memory") for _ in range(21)]
    stem.side_effect = errors
    with pytest.raises(RuntimeError) as caught:
        stage(Path("stem.wav"), Path("out"))
    assert caught.value is errors[0]
    _assert_exhausted(stem, waits)


def test_ordinary_stem_failure_keeps_fallback(waits, stem):
    stem.side_effect = RuntimeError("bad checkpoint")
    source = Path("stem.wav")
    assert processing._denoise_vocals_step(source, Path("out")) is source
    stem.assert_called_once()
    waits.sleep.assert_not_called()


def _wrapped(error, depth, link="__cause__"):
    for _ in range(depth):
        wrapper = RuntimeError("loading checkpoint")
        setattr(wrapper, link, error)
        error = wrapper
    return error


@pytest.mark.parametrize(("depth", "link"), [(4, "__cause__"), (8, "__cause__"), (1024, "__context__")])
def test_stem_preserves_deep_cuda_failure(waits, stem, depth, link):
    error = _wrapped(RuntimeError("CUDA out of memory"), depth, link)
    stem.side_effect = error
    with pytest.raises(RuntimeError) as caught:
        processing._denoise_vocals_step(Path("stem.wav"), Path("out"))
    assert caught.value is error
    _assert_exhausted(stem, waits)


def test_deep_host_failure_prevents_gpu_retry_and_stem_fallback(waits, stem):
    error = RuntimeError("CUDA out of memory")
    error.__cause__ = _wrapped(MemoryError(), 32)
    stem.side_effect = error
    with pytest.raises(RuntimeError) as caught:
        processing._denoise_background_step(Path("stem.wav"), Path("out"))
    assert caught.value is error
    stem.assert_called_once()
    waits.sleep.assert_not_called()


def test_exception_chain_stops_at_first_repeated_exception():
    outer = RuntimeError("wrapper")
    inner = RuntimeError("wrapper")
    outer.__cause__ = inner
    inner.__context__ = outer
    assert list(islice(oom_report.exception_chain(outer), 3)) == [outer, inner]


@pytest.fixture
def float_writer(monkeypatch):
    writer = Mock()
    monkeypatch.setattr(processing, "sf", SimpleNamespace(info=Mock(return_value=SimpleNamespace(subtype="PCM_16"))))
    monkeypatch.setattr(processing, "_write_float_blocks_atomic", writer)
    monkeypatch.setattr(processing, "log_msg", Mock())
    return writer


@pytest.mark.parametrize(
    "error", [MemoryError(), OSError(errno.ENOMEM, "localized"), RuntimeError("Error opening 'stem.wav': Internal malloc () failed.")]
)
def test_float_pcm_allocation_failure_fails_the_stem(float_writer, error):
    float_writer.side_effect = error
    with pytest.raises(type(error)) as caught:
        processing._ensure_float_pcm(Path("stem.wav"))
    assert caught.value is error


def test_float_pcm_ordinary_failure_keeps_original_stem(float_writer):
    source = Path("stem.wav")
    float_writer.side_effect = RuntimeError("unsupported format")
    assert processing._ensure_float_pcm(source) is source
    float_writer.assert_called_once()


@pytest.mark.parametrize(
    "stage", [processing._denoise_vocals_step, processing._denoise_background_step, processing._denoise_full_audio_step]
)
def test_denoise_resume_retries_interrupted_conversion(monkeypatch, float_writer, stem, stage):
    """The first invocation produced a clean stem before running out of RAM."""
    source, output = Path("input.wav"), Path("out/clean.wav")
    processing._existing_denoised_output.side_effect = [None, output]
    denoise = Mock(return_value=output)
    monkeypatch.setattr(processing, "_denoise_whole", denoise)
    float_writer.side_effect = [MemoryError(), None]
    with pytest.raises(MemoryError):
        stage(source, output.parent)
    assert stage(source, output.parent) == output
    denoise.assert_called_once()
    assert [attempt.args[0] for attempt in float_writer.call_args_list] == [output, output]


@pytest.mark.parametrize("failed", [0, 1])
def test_separation_resume_finishes_only_unconverted_stems(monkeypatch, float_writer, failed):
    """A failure on the second stem leaves the first in float PCM across invocations."""
    source = Path("input.wav")
    pair = Path("out/vocals.wav"), Path("out/background.wav")
    converted = set()

    def write(path, info, temp_path):
        if path == pair[failed] and float_writer.call_count == failed + 1:
            raise MemoryError()
        converted.add(path)

    float_writer.side_effect = write
    processing.sf.info.side_effect = lambda name: SimpleNamespace(subtype="FLOAT" if Path(name) in converted else "PCM_16")
    monkeypatch.setattr(processing, "_verify_separation_output", Mock(return_value=pair))
    with pytest.raises(MemoryError):
        processing._resolve_separation_result(Path("out"), source, pair)
    assert processing._separate_stems_step(source, Path("out")) == pair
    assert converted == set(pair)
    assert float_writer.call_count == 3


def test_vr_host_oom_fails_stem_without_wait(waits, stem, monkeypatch):
    load = Mock(side_effect=OSError(errno.ENOMEM, "localized"))
    stem.return_value = _vr_separator("UVR-DeNoise.pth", load)
    monkeypatch.setattr(processing._tape_context, "scaled_input", lambda source, _: source)
    with pytest.raises(OSError) as caught:
        processing._denoise_background_step(Path("stem.wav"), Path("out"))
    assert caught.value is load.side_effect
    load.assert_called_once()
    waits.sleep.assert_not_called()
