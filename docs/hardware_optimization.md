# Hardware Optimization

- **Auto-Detection**: The `get_optimal_settings()` function detects CPU cores,
  GPU VRAM, and acceleration backends across Linux, macOS, and Windows.
- **Profiles**:
  - `EXTREME` (24GB+ VRAM): Batch size 32. **Parallel Processing Enabled**.
  - `HIGH` (15GB–\<24GB VRAM): Batch size 8.
  - `MID` (10GB–\<15GB VRAM): Batch size 4.
  - `LOW` (\<10GB VRAM): Batch size 1.
  - `MPS` (Apple Silicon Unified Memory): Batch size selected dynamically from
    unified-memory size by `_detect_mps_backend()` / `_apply_vram_profile()`
    (32 / 8 / 4 / 1 on the same thresholds as the VRAM profiles), Metal
    Performance Shaders acceleration.
- **OOM Resiliency**: `attempt_run_with_retry` and `attempt_cpu_run_with_retry`
  dynamically reduce batch sizes/threads on failure.
- **Dynamic Linker Injection**: Linux (`LD_LIBRARY_PATH`) and Windows dynamic
  linkers inject CUDNN/CUBLAS libraries from in-project virtualenvs on
  NVIDIA/CUDA platforms. On macOS, Apple Silicon MPS uses native Metal frameworks
  and does not require CUDA dynamic library injection.

## AMD Cards (Vega 56 and Newer)

Since v1.6.0 an AMD card runs the neural denoiser and the RoFormer stem split
on Windows and Linux, where there is no usable NVIDIA card. PyTorch has no
Windows build for a Vega (ROCm covers newer cards only, and `torch-directml`
stopped at torch 2.4), so the app uses ONNX Runtime's WebGPU plugin
(`onnxruntime-ep-webgpu`), which draws on Direct3D 12 or Vulkan.

- **Cards**: any AMD card with a Direct3D 12 or Vulkan driver: Vega 56 and 64,
  Radeon VII, RX 400 and newer. Graphics built into an AMD processor are left
  out unless `amd_gpu: on`.
- **First use**: each model is converted once, into `models/webgpu/` (127 MB
  for UVR-DeNoise, 916 MB for the Mel-RoFormer denoiser), and the card then
  computes one block of noise beside the processor. A card whose answer differs
  by more than -60 dB, or that is slower than the processor, is not used, and
  the log says so. The result is kept per card. A model file you replace is
  converted and checked again, even under the same name.
- **When a card fails** in the middle, the processor finishes the file.
- **What stays on the processor**: Resemble-Enhance (`hybrid`,
  `multipass_auto`), the time alignment and every FFmpeg and cathar stage.
- **Linux** needs a Vulkan driver (`libvulkan1` and `mesa-vulkan-drivers` on
  Debian and Ubuntu, `vulkan-loader` and `mesa-vulkan-drivers` on Fedora).
  Vulkan gives no adapter number, so with several graphics adapters the plugin
  picks one itself; the app then names it "the default Vulkan adapter" and
  checks it like any other.
- **Setting**: `amd_gpu` in `config.yaml` (`auto`, `on`, `off`).

`python scripts/audit_hardware.py` names the card under `amd_gpu`, and the
start banner reads `WebGPU (AMD Accelerated)`.

Measured on the graphics built into a Ryzen processor, the only AMD device
available for testing: a 20 s clip through the
Mel-RoFormer denoiser took 52 s, against 145 s on four of the processor's
cores, and its output differs by -104 dB. UVR-DeNoise took 17 s against 18 s
(-113 dB). A Vega itself has not been
tested; the check above is what decides on such a card.
