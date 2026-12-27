"""cathar's WAV files past 4 GiB (`modules/wav_rf64.py`).

cathar 0.8.0 (symphonia) refuses RF64 input ("no suitable format reader found") but reads a plain RIFF whose sizes
read 0xFFFFFFFF to its end; its own writer wraps a size past 4 GiB (a 3.6 h 48 kHz stereo output read as 29.6 min
by soundfile and ffmpeg alike). `cathar_files` hands cathar a plain copy of an RF64 input and rewrites an oversize
output as RF64, sample for sample; on files under the limit it does nothing, so their bytes stay as they were.
"""

import contextlib
import os
import subprocess
import uuid
from pathlib import Path

from .utils import FFMPEG_BIN
from .wav_rf64 import frames_on_disk, is_oversize, is_rf64

COPY_TIMEOUT_S = 3600


def _copy(source, target, input_args, rf64_mode):
    cmd = [FFMPEG_BIN, "-y", "-v", "error", *input_args, "-i", str(source), "-c:a", "copy", "-rf64", rf64_mode, "-f", "wav", str(target)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=COPY_TIMEOUT_S)


def plain_copy(path):
    """A plain RIFF copy of an RF64 file next to it, sample for sample, for a reader that refuses RF64. The copy's
    name is unique to the call, so two cathar calls on one stem never share it; a failed copy leaves no part behind."""
    path = Path(path)
    target = _unique(path, "riff")
    try:
        _copy(path, target, (), "never")
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return target


def _unique(path, kind):
    """A sibling name for a temporary copy of `path`, unique to this process and call."""
    return path.with_name(f"{path.stem}.{kind}.{os.getpid()}_{uuid.uuid4().hex[:8]}.wav")


def widen(path):
    """Rewrites an oversize RIFF WAV with wrapped sizes as RF64, sample for sample; a file under the limit, or one
    already RF64, is left alone. Raises RuntimeError when the rewrite does not hold every frame on disk."""
    path = Path(path)
    if not path.is_file() or not is_oversize(path) or is_rf64(path):
        return path
    expected = frames_on_disk(path)
    target = _unique(path, "rf64")
    try:
        _copy(path, target, ("-ignore_length", "1"), "auto")
        got = frames_on_disk(target)
        if got != expected:
            raise RuntimeError(f"{path}: RF64 rewrite holds {got} frames, the file {expected}")
        os.replace(target, path)
    finally:
        target.unlink(missing_ok=True)
    return path


def _readable(path):
    """`path` itself, or a plain copy of it when it is an RF64 file."""
    return plain_copy(path) if path.is_file() and is_rf64(path) else path


def _remove(paths):
    for path in paths:
        path.unlink(missing_ok=True)


@contextlib.contextmanager
def cathar_files(input_wav, output_wav=None):
    """Yields the path cathar should read for `input_wav` (a plain copy when it is RF64); once the block succeeds,
    `output_wav`, when given, is rewritten as RF64 if cathar wrapped its sizes."""
    source = Path(input_wav)
    readable = _readable(source)
    copies = [] if readable == source else [readable]
    try:
        yield readable
    except BaseException:
        _remove(copies)
        raise
    else:
        # The copy goes first: the rewrite needs its disk space.
        _remove(copies)
        if output_wav is not None:
            widen(output_wav)
