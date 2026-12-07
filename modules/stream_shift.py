"""The shift sync's write, block by block.

The whole-tape version read the processed track as float64 and rolled a copy (about 5 GB per tape-hour at 44.1 kHz
stereo). This one assembles the output in blocks of `BLOCK_FRAMES`: zeros where the shift opens a gap, the source
frames in order, the same float64 values handed to the same FLOAT writer, so the file is byte for byte the one
the roll wrote (`tests/unit/test_stream_shift.py`).
"""

from pathlib import Path

import numpy as np
import soundfile as sf

from .memory_guard import reraise_unrecoverable
from .utils import _remove_if_exists, _replace_with_valid_audio, log_msg
from .wav_rf64 import sf_format

BLOCK_FRAMES = 1 << 20


def layout(frames, shift_samples):
    """`(lead zeros, skipped source frames, copied frames, tail zeros)` of a roll by `shift_samples` whose wrapped part
    is zeroed, as `np.roll` and the zeroing laid it out."""
    lead = min(max(shift_samples, 0), frames)
    skip = min(max(-shift_samples, 0), frames)
    return lead, skip, frames - lead - skip, skip


def _out_channels(channels):
    return 2 if channels == 1 else channels


def _read_into(src, block, out_start, lead, skip, body):
    """Fills the part of `block` (output frames from `out_start`) that the source covers, mono doubled."""
    start = max(out_start, lead)
    stop = min(out_start + len(block), lead + body)
    if stop <= start:
        return
    src.seek(skip + start - lead)
    frames = src.read(stop - start, dtype="float64", always_2d=True)
    first = start - out_start
    last = first + len(frames)
    block[first:last] = frames


def _stream(src, temp_path, shift_samples, subtype):
    """Every write but the last is `BLOCK_FRAMES` frames from an output position that is a multiple of it, so
    libsndfile's internal conversion buffers (and with them the PEAK chunk it derives) fall where the single
    whole-tape write put them."""
    channels = _out_channels(src.channels)
    lead, skip, body, _tail = layout(src.frames, shift_samples)
    with sf.SoundFile(str(temp_path), "w", src.samplerate, channels, subtype, format=sf_format(src.frames, channels, subtype)) as dst:
        for out_start in range(0, src.frames, BLOCK_FRAMES):
            block = np.zeros((min(BLOCK_FRAMES, src.frames - out_start), channels))
            _read_into(src, block, out_start, lead, skip, body)
            dst.write(block)


def shift_file(processed_wav, output_wav, shift_samples, subtype="FLOAT"):
    """Writes `processed_wav` shifted by `shift_samples` (positive delays it) to `output_wav` through a temporary file,
    mono doubled to stereo; True when the output was written and validated."""
    path = Path(output_wav)
    temp_path = path.with_suffix(f".tmp{path.suffix}")
    try:
        with sf.SoundFile(str(processed_wav)) as src:
            _stream(src, temp_path, shift_samples, subtype)
        return _replace_with_valid_audio(temp_path, path)
    except Exception as exc:
        reraise_unrecoverable(exc)
        log_msg(f"[Error] Failed to save audio {path}: {exc}", is_error=True)
        _remove_if_exists(temp_path)
        return False
