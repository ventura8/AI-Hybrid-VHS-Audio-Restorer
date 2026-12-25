"""The Moliner & Valimaki two-stage U-Net for historical music, run in its own TensorFlow venv (a model-switch candidate).

E. Moliner and V. Valimaki, "A two-stage U-Net for high-fidelity denoising of historical
recordings", ICASSP 2022 (github.com/eloimoliner/denoising-historical-recordings, MIT). It was
trained on classical music under real gramophone noise (hiss, clicks, thumps) at 44.1 kHz.
It is a discriminative model, deterministic at inference: its first stage adds a predicted
correction to the noisy STFT, its second regresses the clean complex STFT from features
gated by the first; nothing is sampled. It regresses rather than masks, so on material far
from its training it can colour the programme, which is the ear's to judge.

TensorFlow stays out of the main venv (the CUDA torch set and onnxruntime-gpu): the model
runs in `tools/historical-denoise/.venv` (`poetry --directory tools/historical-denoise
install --only main --no-root`), started as a subprocess on `tools/historical-denoise/run_denoise.py`
with the weights and the upstream `unet.py` in `models/historical-denoise/`
(`scripts/download_extra_denoisers.py`, checksum-pinned). Native Windows TensorFlow has no
GPU since 2.11, so it runs on the CPU there.
"""

import subprocess
import sys
from pathlib import Path

from .hygiene import atomic_target
from .memory_guard import reraise_unrecoverable
from .utils import log_msg

ROOT = Path(__file__).resolve().parent.parent
TOOL_DIR = ROOT / "tools" / "historical-denoise"
RUNNER = TOOL_DIR / "run_denoise.py"
MODEL_DIR = ROOT / "models" / "historical-denoise"
MODEL_FILES = ("checkpoint", "checkpoint.index", "checkpoint.data-00000-of-00001", "unet.py")
# A hung child (a stuck TensorFlow thread pool) is killed past 60 x the audio's length + 600 s:
# the CPU render reads about 1x real time, so the bound catches a hang, never a slow render.
TIMEOUT_PER_SECOND = 60.0
TIMEOUT_BASE_S = 600.0
STAGE_FAILURES = (OSError, RuntimeError, ValueError, subprocess.SubprocessError)


def tool_python(tool_dir=TOOL_DIR):
    """The tool venv's interpreter."""
    scripts = "Scripts" if sys.platform == "win32" else "bin"
    name = "python.exe" if sys.platform == "win32" else "python"
    return Path(tool_dir) / ".venv" / scripts / name


def missing(tool_dir=TOOL_DIR, model_dir=MODEL_DIR):
    """What is not provisioned (the venv's interpreter, the runner, a model file), or an empty list."""
    wanted = [tool_python(tool_dir), Path(tool_dir) / RUNNER.name] + [Path(model_dir) / name for name in MODEL_FILES]
    return [str(path) for path in wanted if not path.is_file()]


def target_path(input_wav, output_dir):
    """Where the stage writes its result for a given input."""
    return Path(output_dir) / f"historical_{Path(input_wav).stem}.wav"


def command(input_wav, output_wav, tool_dir=TOOL_DIR, model_dir=MODEL_DIR):
    """The child's command line; `-I` keeps the caller's folder and environment off its import path."""
    return [str(tool_python(tool_dir)), "-I", str(Path(tool_dir) / RUNNER.name), str(input_wav), str(output_wav), str(model_dir)]


def timeout_for(input_wav):
    """Seconds the child may run: 60 x the audio's length + 600 s."""
    import soundfile as sf

    try:
        length = sf.info(str(input_wav)).duration
    except (OSError, RuntimeError):
        length = 0.0
    return TIMEOUT_PER_SECOND * length + TIMEOUT_BASE_S


def denoise(input_wav, output_dir, tool_dir=TOOL_DIR, model_dir=MODEL_DIR):
    """Denoises a WAV with the two-stage U-Net; the output path, or None when the tool is not provisioned."""
    absent = missing(tool_dir, model_dir)
    if absent:
        log_msg(f"    [Historical U-Net] Not provisioned ({absent[0]}); falling back.", level="WARNING")
        return None
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = target_path(input_wav, output_dir)
    with atomic_target(target) as partial:
        subprocess.run(
            command(Path(input_wav).resolve(), Path(partial).resolve(), tool_dir, model_dir),
            check=True,
            capture_output=True,
            timeout=timeout_for(input_wav),
        )
    log_msg("    [Historical U-Net] Denoised the full mix.")
    return target


STDERR_TAIL_LINES = 12


def stderr_tail(exc):
    """The last `STDERR_TAIL_LINES` lines of a failed child's stderr, as indented log lines ('' without any)."""
    lines = [line for line in _stderr_text(exc).strip().splitlines() if line.strip()][-STDERR_TAIL_LINES:]
    return "".join(f"\n      {line}" for line in lines)


def _stderr_text(exc):
    stderr = getattr(exc, "stderr", None) or b""
    return stderr.decode("utf-8", "replace") if isinstance(stderr, bytes) else str(stderr)


def denoise_or(input_wav, output_dir, fallback):
    """The U-Net's output, or `fallback()` when it is not provisioned or fails (a partial output is removed)."""
    try:
        produced = denoise(input_wav, output_dir)
    except STAGE_FAILURES as exc:
        reraise_unrecoverable(exc)
        log_msg(f"    [Historical U-Net] Failed ({type(exc).__name__}: {str(exc)[:80]}); falling back.{stderr_tail(exc)}", level="WARNING")
        target_path(input_wav, output_dir).unlink(missing_ok=True)
        produced = None
    return produced if produced is not None else fallback()
