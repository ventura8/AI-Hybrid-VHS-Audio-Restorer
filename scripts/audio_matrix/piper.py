"""Thin, deterministic Piper command-line adapter."""

import hashlib
import subprocess
import urllib.request
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PIPER_RUNTIME_ROOT = REPOSITORY_ROOT / "tools" / "piper-tts"
VOICES_REPOSITORY = "https://huggingface.co/rhasspy/piper-voices/resolve"
# The upstream retrains voices in place on its main branch (38 of the catalog's 50 between 2026-11-09 and
# 2026-12-24), which is all Piper's own downloader reads. This revision, of 2026-11-02, holds every model
# languages.json pins, so the fixtures stay the same ones.
VOICES_REVISION = "e7229f7d33a10e145e109b886d661984201ac3c4"


def verify_checksum(model_path, expected_checksum):
    """Verify the upstream MD5 or SHA-256 checksum of a downloaded model."""
    data = Path(model_path).read_bytes()
    if len(expected_checksum) == 32:
        # The upstream publishes MD5 for some voices; it only detects a corrupt download here.
        digest = hashlib.md5(data, usedforsecurity=False).hexdigest()
    else:
        digest = hashlib.sha256(data).hexdigest()
    return digest.lower() == expected_checksum.lower()


def _piper_python_candidates():
    """Return the isolated Piper interpreter locations for the current OS."""
    return (PIPER_RUNTIME_ROOT / ".venv" / "Scripts" / "python.exe", PIPER_RUNTIME_ROOT / ".venv" / "bin" / "python")


def resolve_piper_python(override=None):
    """Return the isolated Piper Python interpreter or raise an actionable error."""
    candidates = (Path(override),) if override else _piper_python_candidates()
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise RuntimeError("Piper runtime is missing; run the project installer to provision tools/piper-tts/.venv.")


def synthesize(text, model_path, output_path, python_executable=None):
    """Create a WAV using Piper's zero-noise deterministic settings."""
    piper_python = resolve_piper_python(python_executable)
    command = [
        str(piper_python),
        "-m",
        "piper",
        "--model",
        str(model_path),
        "--output-file",
        str(output_path),
        "--noise-scale",
        "0",
        "--noise-w",
        "0",
        "--length-scale",
        "1.0",
    ]
    # UTF-8 explicitly: text=True alone encodes stdin with the platform default, which on
    # Windows is a legacy codepage. Every non-Latin voice then dies with a charmap
    # UnicodeEncodeError before Piper sees a byte -- Arabic, Hindi, Japanese, Greek and the
    # rest of the fixture languages simply could not be generated on Windows.
    subprocess.run(command, input=text, text=True, encoding="utf-8", errors="replace", check=True, timeout=120)


def voice_url(voice, extension):
    """The address of one of a voice's two files at the pinned revision of the upstream repository."""
    code, name, quality = voice.split("-", 2)
    return f"{VOICES_REPOSITORY}/{VOICES_REVISION}/{code.split('_')[0]}/{code}/{name}/{quality}/{voice}{extension}"


def _download(url, target):
    """Fetch URL into TARGET, which appears only once the whole file has arrived."""
    partial = target.with_name(f"{target.name}.part")
    urllib.request.urlretrieve(url, partial)
    partial.replace(target)


def _is_verified(model_path, config_path, expected_md5):
    """Whether both files of a voice are there and the model is the pinned one."""
    return model_path.is_file() and config_path.is_file() and verify_checksum(model_path, expected_md5)


def ensure_voice(voice, expected_md5, voices_dir):
    """Download a pinned voice once and return its verified ONNX model path."""
    voices_dir = Path(voices_dir)
    model_path = voices_dir / f"{voice}.onnx"
    config_path = model_path.with_suffix(".onnx.json")
    if _is_verified(model_path, config_path, expected_md5):
        return model_path
    voices_dir.mkdir(parents=True, exist_ok=True)
    _download(voice_url(voice, ".onnx"), model_path)
    _download(voice_url(voice, ".onnx.json"), config_path)
    if not _is_verified(model_path, config_path, expected_md5):
        model_path.unlink(missing_ok=True)
        raise RuntimeError(f"Piper checksum mismatch for {voice}: {model_path}")
    return model_path
