"""Which AMD card the neural stage takes and what it is called (modules/amd_gpu.py), with a stand-in for the plugin."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from modules import amd_gpu, config, ui

EP = "WebGpuExecutionProvider"


def _device(vendor=amd_gpu.AMD_VENDOR_ID, ep_name=EP, **metadata):
    return SimpleNamespace(ep_name=ep_name, device=SimpleNamespace(vendor_id=vendor, metadata=metadata))


VEGA = _device(Description="Radeon RX Vega", Discrete="1", DxgiVideoMemory="8176 MB", DxgiHighPerformanceIndex="0")
BUILT_IN = _device(Description="AMD Radeon(TM) Graphics", Discrete="0", DxgiVideoMemory="2021 MB", DxgiHighPerformanceIndex="1")
NVIDIA = _device(vendor=0x10DE, Description="NVIDIA", Discrete="1")


@pytest.fixture(name="machine")
def _machine(monkeypatch):
    """A function giving this machine the named devices and mode; torch drives no GPU."""
    runtime = MagicMock()
    plugin = SimpleNamespace(get_ep_name=lambda: EP, get_library_path=lambda: "plugin.dll")
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    monkeypatch.setitem(sys.modules, amd_gpu.PLUGIN, plugin)
    monkeypatch.setattr(amd_gpu, "_other_gpu", lambda: False)

    def give(*devices, mode="auto"):
        runtime.get_ep_devices.return_value = list(devices)
        monkeypatch.setattr(config, "AMD_GPU", mode)
        amd_gpu.device.cache_clear()
        return runtime

    return give


def test_auto_takes_the_card_and_leaves_built_in_graphics_and_other_makers(machine):
    machine(_device(ep_name="CPUExecutionProvider"), NVIDIA, BUILT_IN, VEGA)
    assert (amd_gpu.device(), amd_gpu.name()) == (VEGA, "Radeon RX Vega")
    assert amd_gpu.memory_gb() == pytest.approx(7.98, abs=0.01)
    machine(NVIDIA, BUILT_IN)
    assert (amd_gpu.device(), amd_gpu.name(), amd_gpu.memory_gb()) == (None, None, 0.0)


def test_on_allows_built_in_graphics_after_a_card(machine):
    machine(BUILT_IN, mode="on")
    assert amd_gpu.device() is BUILT_IN
    machine(BUILT_IN, VEGA, mode="on")
    assert amd_gpu.device() is VEGA


def test_a_driver_that_names_little_counts_as_a_card(machine):
    machine(_device())
    assert (amd_gpu.name(), amd_gpu.memory_gb()) == ("AMD GPU", 0.0)


def test_another_gpu_off_or_a_failing_plugin_leave_the_processor(machine, monkeypatch):
    runtime = machine(VEGA, mode="off")
    assert amd_gpu.device() is None
    machine(VEGA)
    runtime.register_execution_provider_library.side_effect = RuntimeError("no Vulkan loader")
    assert amd_gpu.device() is None
    runtime.register_execution_provider_library.side_effect = None
    machine(VEGA)
    monkeypatch.setattr(amd_gpu, "_other_gpu", lambda: True)
    assert amd_gpu.device() is None


def test_torch_s_own_gpu_is_seen():
    own = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    with patch.object(amd_gpu.importlib, "import_module", return_value=own):
        assert amd_gpu._other_gpu() is True
    with patch.object(amd_gpu.importlib, "import_module", side_effect=ImportError):
        assert amd_gpu._other_gpu() is False


def test_the_session_names_the_adapter(machine):
    runtime = machine(VEGA)
    amd_gpu.session("net.onnx")
    options = runtime.SessionOptions.return_value
    options.add_provider_for_devices.assert_called_once_with([VEGA], {"adapterIndex": "0"})
    assert runtime.InferenceSession.call_args.args == ("net.onnx", options)
    assert amd_gpu._adapter(_device()) == {}


def test_an_adapter_the_plugin_picks_itself_is_not_called_the_card(machine):
    card = _device(Description="Radeon RX Vega")
    machine(card, _device(ep_name="CPUExecutionProvider"))
    assert amd_gpu.name() == "Radeon RX Vega"
    machine(card, _device(vendor=0x8086, Description="Intel"))
    assert amd_gpu.name() == amd_gpu.UNKNOWN_ADAPTER


def test_the_stage_cache_reads_the_cards_verdicts(machine, tmp_path):
    folder = tmp_path / amd_gpu.FOLDER
    folder.mkdir()
    (folder / "net.json").write_bytes(b"{}")
    (folder / "net.tmp.123-abcd.json").write_bytes(b"{")  # another file of the batch is writing its own
    machine(NVIDIA)
    assert amd_gpu.verdicts(tmp_path) == {}
    machine(VEGA)
    assert amd_gpu.verdicts(tmp_path) == {"net.json": b"{}".hex()}


def test_the_banner_names_the_card(machine):
    machine(VEGA)
    no_other = patch.multiple(ui, _has_cuda_backend=lambda: False, _has_mps_backend=lambda: False, _has_xpu_backend=lambda: False)
    with no_other:
        assert ui._get_torch_backend("none") == "WebGPU (AMD Accelerated)"
        assert ui._gpu_line("none") == "Radeon RX Vega (7.98 GB VRAM)"
