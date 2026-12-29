"""AMD cards (Vega 56 and 64, Radeon VII, RX 400 and newer) for the neural stage, through ONNX Runtime's WebGPU plugin.

PyTorch has no build for a Vega on Windows (ROCm left it, torch-directml stopped at torch 2.4), so the app ran the
neural models on the processor there. The plugin (`onnxruntime-ep-webgpu`) draws on Direct3D 12 or Vulkan, which every
GCN card since 2016 has, and registers into the installed onnxruntime beside CUDA. Only a machine with no usable NVIDIA
card and no Apple GPU asks for it, so nothing changes elsewhere.
"""

import functools
import importlib

from . import config as cfg
from .utils import log_msg

AMD_VENDOR_ID = 0x1002
PLUGIN = "onnxruntime_ep_webgpu"
REGISTRATION = "ai_restore_webgpu"


def _other_gpu():
    """Whether torch already drives a GPU here (NVIDIA or Apple)."""
    try:
        torch = importlib.import_module("torch")
        return bool(torch.cuda.is_available() or torch.backends.mps.is_available())
    except (ImportError, AttributeError):
        return False


def _discrete(device):
    """Whether the device is a card of its own; a driver that does not say (Vulkan) counts as one."""
    return str(dict(device.device.metadata).get("Discrete", "1")) != "0"


def _memory_mb(device):
    """The dedicated memory the driver reports, in MB; 0 when it does not say."""
    digits = "".join(filter(str.isdigit, str(dict(device.device.metadata).get("DxgiVideoMemory", ""))))
    return int(digits or 0)


def _usable(device, mode):
    """Whether the device is an AMD one that `mode` allows."""
    return device.device.vendor_id == AMD_VENDOR_ID and (mode == "on" or _discrete(device))


def _devices(mode):
    """The AMD devices the plugin offers, cards of their own first, then by memory; `mode` 'auto' leaves the others out."""
    onnxruntime = importlib.import_module("onnxruntime")
    plugin = importlib.import_module(PLUGIN)
    onnxruntime.register_execution_provider_library(REGISTRATION, plugin.get_library_path())
    found = [device for device in onnxruntime.get_ep_devices() if device.ep_name == plugin.get_ep_name() and _usable(device, mode)]
    return sorted(found, key=lambda device: (_discrete(device), _memory_mb(device)), reverse=True)


@functools.cache
def device():
    """The AMD device the neural stage runs on, or None; asked once per process."""
    mode = cfg.AMD_GPU
    if mode == "off" or _other_gpu():
        return None
    try:
        found = _devices(mode)
    except Exception as exc:  # a missing plugin, driver or Vulkan loader leaves the processor in charge
        log_msg(f"    [AMD GPU] Not available ({type(exc).__name__}: {exc}); the processor is used.", level="DEBUG")
        return None
    return found[0] if found else None


def name():
    """The AMD device's name, or None when none is used."""
    found = device()
    return None if found is None else str(dict(found.device.metadata).get("Description") or "AMD GPU")


def memory_gb():
    """The AMD device's dedicated memory in GB; 0.0 when none is used or the driver does not say."""
    found = device()
    return 0.0 if found is None else _memory_mb(found) / 1024.0


def _adapter(found):
    """The plugin's options that pick `found`: it takes the strongest adapter of the machine unless it is told the
    number, whatever device the session names. Direct3D lists them strongest first; Vulkan gives no number."""
    index = dict(found.device.metadata).get("DxgiHighPerformanceIndex")
    return {} if index is None else {"adapterIndex": str(index)}


def session(model_path):
    """An ONNX Runtime session of `model_path` on the AMD device."""
    onnxruntime = importlib.import_module("onnxruntime")
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    options.add_provider_for_devices([device()], _adapter(device()))
    return onnxruntime.InferenceSession(str(model_path), options)
