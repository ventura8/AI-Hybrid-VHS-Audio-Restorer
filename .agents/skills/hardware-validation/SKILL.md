---
name: hardware-validation
description: >-
  Generate deterministic Piper speech fixtures and audit or validate local
  CPU, CUDA, ONNX Runtime, and DirectML restoration hardware.
---

# Hardware Validation

Use this skill when validating the restoration pipeline on a real machine or
when preparing reproducible synthetic audio fixtures. It is opt-in: do not
download voice models, generate long-form audio, or start model inference
without the user's request.

## Audit first

Run `poetry run python scripts/audit_hardware.py` before choosing validation
workloads. Treat the resulting JSON as the authoritative local capability
record: GPU detection alone does not prove that PyTorch or ONNX Runtime can
execute on it.

On Windows, also run `scripts/audit_hardware.ps1`; it reports the driver view
from `nvidia-smi` when that executable is present.

## Generate fixtures

The checked-in language catalog includes every Piper language represented by the
reference voice matrix. Each voice has an upstream MD5 pin, and both its files
come from the repository revision in `scripts/audio_matrix/piper.py`. Upstream
retrains voices in place on `main` (38 of our 50 within six weeks, found on
2026-12-24 when the generator refused one), so never fetch them with Piper's
own downloader, and never re-pin a checksum without moving that revision.
Generate every language with zero noise and noise-width scales:

```powershell
poetry run python scripts/generate_audio_matrix.py core --language all
```

Piper must run only from `tools/piper-tts/.venv`, which is provisioned by the
project installer. This prevents Piper's CPU-only ONNX Runtime dependency from
overwriting the main CUDA/TensorRT runtime. When that venv is absent, provision
it yourself before validating -- it is the installer's own command, and a
missing runtime is not a reason to skip the matrix:

```bash
POETRY_REQUESTS_TIMEOUT=600 POETRY_VIRTUALENVS_CREATE=true POETRY_VIRTUALENVS_IN_PROJECT=true \
  .venv/bin/python -m poetry --directory tools/piper-tts install --only main --no-root --no-interaction
```

`tools/piper-tts/pyproject.toml` pins `piper-tts` with its `ja` and `zh`
extras; the catalog's Japanese and Chinese voices need `pyopenjtalk-plus` and
`g2pW`, which the bare package does not carry. On Windows, rerun
`install_dependencies.ps1` in an existing checkout instead.

Use `short` for a fast accelerator smoke check, `mid` for quality validation,
and `longform` only when sustained VRAM and thermal validation is intended.
Fixtures and ground-truth sidecars are written beneath `artifacts/audio-matrix`.

## Validate safely

Preview the selected fixtures and all ten canonical modes without inference:

```powershell
poetry run python scripts/run_hardware_validation.py core
```

In a git worktree this fails with "Generate fixtures first": `artifacts/` is
per checkout, so the worktree has no fixtures. Point it at the main
checkout's set with
`--fixtures-dir <main checkout>\artifacts\audio-matrix`.

Pytest checks under `tests/hardware/` serve as metadata, planning, and dry-run
verification checks rather than physical GPU validation; they inspect catalog
integrity, monkeypatch device settings, and build dry-run reports without model
inference. Physical execution tests are strictly opt-in and skipped unless
the operator explicitly sets `AI_RESTORE_HARDWARE_TESTS=1`. Add `--execute` to
`run_hardware_validation.py` only when actual inference and runner report
validation on physical hardware are intended.

`scripts/validate_fixture_realism.py` patches `modules/config.py` per
comparison. A patch that lands is not enough: a setting whose stage ships off
never reaches that stage, and on 2026-12-04 the factor, probe and tonal-gate
rows read identical numbers on both sides because `apl_enable_spectral_denoise`
is off (the tonal gate and the probe are still read by other stages: hum
canceller, plosive tamer, post-neural suppressor, scanner). Those rows now use
the `subtraction_on_*` variants, the probe row is judged on speech-led classes
only, and the script refuses to start when a setting a comparison needs
(`EFFECTIVE`) is off or its settings resolve the same; the DeepFilterNet row
needs `neural_model_switch` empty. After rendering it warns of byte-identical
sides per class (`dead_comparisons` in the summary), since the subtraction's
SNR gate can still leave both sides one chain (`docs/validation.md`, "Does it
predict real tape"). When a stage is switched off by default, re-check the
comparisons that read it.

The validator and `scripts/sweep_denoise_settings.py` pass `--single-pass` to
their scorers (`score_reference.py`, `measure_tradeoff.py`), which turns
two-pass off. Every fixture reads one scene, and since v1.5.2 such a tape can
ship a planned version, whose preset can overrule the setting being compared.
Run the scorers without the switch to score the app as shipped.

## Long-tape memory test

A 3-4 h tape must restore inside 64 GB (the user, 2026-12-03). The kit in
`D:\ai_restore_work\long_tape_test` (`build_tapes.py`, `run_long_tape.py`
and `.cmd`, `run_declip_proof.cmd`) builds 3 h and 4 h tapes and records the
whole process tree's RAM per stage. It needs an idle machine, fails a run
over 60 GB and kills the tree over 62 GB. Run `rmdir wt\models` before
`git worktree remove`, and never robocopy through that junction. Usage and
the measured peaks: `docs/validation.md`, "Long-tape memory test".

## Identity e2e driver

The identity e2e driver, `run.ps1 <sha>` in
`D:/ai_restore_work/ident_e2e/v152/`, renders the apl, cat, apl2 and auto
clips on a commit and compares them with the incumbent's (`progress.log`
per run). Each clip waits for free commit first: a 40 GB gate never opened
beside the campaign (2026-12-08), 20 GB did. Exit codes logged: 0 on every
finished clip, a blank code where the process handle was not kept (read
`$p.Handle` before `WaitForExit`), and `SKIPPED memory` when the gate's
deadline passes.

## The machines' limits (v1.5.2)

- Desktop (RTX 5090, Ryzen 9 9950X3D): the commit limit is 124 GB (the C:
  pagefile stays at 64 GB). The CPU's integrated GPU (a 2-CU Radeon) is
  useless for our models. Run at most two GPU screens plus one CPU job at
  a time; the declip identity proof alone peaks at about 50 GB of commit,
  so start it only beside nothing else heavy.
- Laptop: its GPU throttles thermally (86 C, half clock) unless it stands
  on a laptop stand (79 C, then power-capped, not heat-capped). Put it on
  the stand before a GPU screen, or its timings mislead.

## GPU driver crashes under load

On 2026-12-03, 12-06 and 12-08 the desktop (RTX 5090) blue-screened or hung
under heavy GPU load: concurrent CUDA restoration renders, and Topaz Video AI
on 12-06. Both dumps read bugcheck 0x7F, arg1 8: a kernel stack overflow in a
System thread full of `nvlddmkm.sys` 32.0.16.2140 (NVIDIA 621.40) frames,
faulting in `nt!EtwWrite` called from `nvlddmkm+0x107ddf`. A GPU TDR
(LiveKernelReports `Kernel_117`) came about 1.5 min before each. Driver
621.47 replaced it on 2026-12-08.

To diagnose the next one: copy the minidumps out of `C:\Windows\Minidump`
from a UAC-elevated shell, open them with WinDbg's `cdbX64` alias, and look
in `C:\Windows\LiveKernelReports` for TDRs. Event 6008's "previous shutdown"
time is a stale heartbeat: take the crash time from Kernel-Power 41.

## Pass 2 sample identity

Use `scripts/check_two_pass_identity.py` with a pinned baseline checkout,
the same source clips and a fresh output directory. Compare decoded
samples before claiming a speed gain. In the first v1.5.2 comparison the
seven-minute HT08 tape took 559 s versus 805 s with identical samples.
All eight second-round clips matched. That round recorded no timing.
Keep subsequent measurements separate from those two results.

## AMD cards

The AMD path (`modules/amd_gpu.py`, v1.6.0) can be tested on the graphics built
into an AMD processor, with `amd_gpu: on` and `CUDA_VISIBLE_DEVICES=-1` so
torch reports no GPU. Facts that cost time (2026-12-29):

- The plugin uses the machine's strongest adapter whatever device the session
  is given. Only the provider option `adapterIndex` (the device's
  `DxgiHighPerformanceIndex`) moves it. Without it a test meant for the AMD
  graphics ran on the RTX card and failed with `E_INVALIDARG`.
- A WebGPU stage binds few storage buffers: a `Split` into 60 bands or one
  `Concat` of them fails. `roformer_core.join` joins six at a time.
- Attention over a whole block passes the card's buffer limit:
  `SlicedAttention` computes it in slices.
- Run the network once before tracing it, or the rotary tables enter the graph
  malformed.
- No Vega was available: nothing here has run on one.
