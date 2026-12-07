"""The whole tape's noise prints and input gain, handed to a two-pass render of one group (`two_pass_model_switch`).

A group rendered alone learns its noise from its own few minutes and is peak-normalised on its own peak: the
reference suppressor's quantile print and pause print (`spectral_suppress.reference_noise`, `pause_print`), cathar's
learned print (`cathar._learned_print`) and the separator's input gain (`denoise_chunking.whole_file_input_gain`,
0.9 over the peak when the peak passes 0.9). A switched model's render must differ from the incumbent only by its
model, so two-pass learns these once on the whole pre-conditioned tape and writes them into a folder named by their
content; the child render reads them through `tape_context_dir` in its overlay configuration.

Empty (the default, and every render outside a switched child) reads nothing here, so every other output keeps its
bytes. The folder's name changes with its content, so the stage cache, whose key holds the setting, never replays a
neural output made under another tape's gain.
"""

import hashlib
import json
import math
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config as cfg
from . import wav_blocks
from .hygiene import atomic_target

REFERENCE_NAME = "reference_print.npz"
CATHAR_NAME = "cathar_print.np.json"
GAIN_NAME = "input_gain.json"


@dataclass
class ReferencePrint:
    """The reference suppressor's whole-tape noise power per bin, its depth under the loud frames, its pause print."""

    noise: np.ndarray
    depth: float
    pause: np.ndarray


def folder():
    """The context folder this render reads, or None (the default: the render learns everything on its own audio)."""
    text = cfg.TAPE_CONTEXT_DIR.strip()
    return Path(text) if text else None


def _file(name):
    root = folder()
    if root is None:
        return None
    path = root / name
    return path if path.is_file() else None


def reference_print():
    """The whole tape's reference print, or None without a context (or without one in it)."""
    path = _file(REFERENCE_NAME)
    if path is None:
        return None
    with np.load(str(path)) as data:
        return ReferencePrint(np.asarray(data["noise"]), float(data["depth"]), np.asarray(data["pause"]))


def cathar_print():
    """The whole tape's cathar noise print (JSON for `cathar denoise --noiseprint`), or None."""
    return _file(CATHAR_NAME)


def input_gain():
    """The separator's input gain on the whole tape, or None."""
    path = _file(GAIN_NAME)
    if path is None:
        return None
    return float(json.loads(path.read_text(encoding="utf-8"))["gain"])


def _input_key(input_wav):
    """A short digest of the input's size and modification time: a cached scaled copy of an input rewritten under the
    same name (another group, a re-render) is never reused."""
    stat = Path(input_wav).stat()
    return hashlib.sha256(f"{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8")).hexdigest()[:12]


def scaled_input(input_wav, denoised_output_dir):
    """The separator's input (`processing._denoise_whole`), or with a context the input at the whole tape's gain,
    written beside the output folder (the separator reads every WAV inside it): the group is then fed at the tape's
    level, and under the separator's 0.9 threshold it is not normalised again. Without a context, or at unity gain,
    the input itself. Written block by block (`wav_blocks.copy_float`), never whole in memory."""
    gain = input_gain()
    if gain is None or math.isclose(gain, 1.0, rel_tol=1e-12, abs_tol=0.0):
        return input_wav
    target = Path(denoised_output_dir).parent / "tape_gain" / f"{Path(input_wav).stem}_g{gain:.9g}_{_input_key(input_wav)}.wav"
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        with atomic_target(target) as partial:
            wav_blocks.copy_float(input_wav, partial, gain)
    return target


def build(reference_wav, root, cathar_json=None):
    """Learns the whole tape's prints and gain on `reference_wav` and writes them into `root/tape_<digest>`; returns
    that folder. `cathar_json`, when given, is copied in as the cathar print. A reference print that cannot be learned
    is left out, so the render learns its own (as without the context).

    Each build learns into a staging folder of its own (a unique `tempfile.mkdtemp` name under `root`), renamed to its
    final name in one step: two builds never share or delete each other's staging, and a failed one leaves none."""
    Path(root).mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="staging_", dir=str(root)))
    try:
        _learn_into(staging, reference_wav, cathar_json)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return _settled(staging, Path(root))


def _learn_into(staging, reference_wav, cathar_json):
    """The prints, the gain and the cathar print written into `staging`."""
    from . import denoise_chunking, spectral_suppress

    noise, depth = spectral_suppress.reference_noise(reference_wav)
    if noise is not None:
        pause = spectral_suppress.pause_print(reference_wav, noise)
        np.savez(str(staging / REFERENCE_NAME), noise=noise, depth=np.float64(depth), pause=pause)
    with sf.SoundFile(str(reference_wav)) as reference:
        gain = float(denoise_chunking.whole_file_input_gain(reference))
    (staging / GAIN_NAME).write_text(json.dumps({"gain": gain}), encoding="utf-8")
    if cathar_json is not None and Path(cathar_json).is_file():
        shutil.copyfile(cathar_json, staging / CATHAR_NAME)


def _digest(staging):
    digest = hashlib.sha256()
    for path in sorted(staging.iterdir()):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _settled(staging, root):
    """`staging` (a folder of its own) renamed to `root/tape_<digest of its files>` in one step; when that folder
    already exists (another build of the same content won), it is kept and `staging` removed."""
    final = root / f"tape_{_digest(staging)}"
    try:
        staging.rename(final)
    except OSError:
        if not final.is_dir():
            shutil.rmtree(staging, ignore_errors=True)
            raise
        shutil.rmtree(staging, ignore_errors=True)
    return final
