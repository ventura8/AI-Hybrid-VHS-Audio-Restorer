"""WAV files copied and patched block by block, so a stage that touches a few spans never holds a whole tape.

A four-hour stereo group file is about 11 GB as float32 in memory; the event stages (`event_repair.repair_file`,
`cathar_spans.run_on_events`) and the tape-gain input (`tape_context.scaled_input`) copy it blockwise into a 32-bit
float WAV and then read and write only the spans they change, with `soundfile`'s seek. The copy holds what
`sf.read(..., dtype="float32")` and `sf.write(..., subtype="FLOAT")` would, sample for sample.
"""

import numpy as np
import soundfile as sf

from .wav_rf64 import sf_format

BLOCK = 1 << 20


def read_exact(handle, frames):
    """Read one planned float32 block. SoundFile.blocks() can yield a full buffer after a short read."""
    rows = handle.read(frames, dtype="float32", always_2d=True)
    if len(rows) != frames:
        raise ValueError(f"WAV short read: expected {frames} frames, got {len(rows)}")
    return rows


def copy_float(source, target, gain=None):
    """`source` written to `target` as 32-bit float WAV, `BLOCK` frames at a time, each block times `gain` (float32)
    when one is given. Returns the sample rate."""
    with sf.SoundFile(str(source)) as reader:
        with sf.SoundFile(
            str(target), "w", reader.samplerate, reader.channels, "FLOAT", format=sf_format(reader.frames, reader.channels)
        ) as writer:
            for block in reader.blocks(blocksize=BLOCK, dtype="float32", always_2d=True):
                writer.write(block if gain is None else (block * gain).astype(np.float32))
        return reader.samplerate


def read_rows(handle, first, last):
    """Frames `[first, last)` of an open file as float32 `(frames, channels)`."""
    handle.seek(first)
    return handle.read(last - first, dtype="float32", always_2d=True)


def write_rows(handle, first, rows):
    """`rows` written over the open file's frames from `first`."""
    handle.seek(first)
    handle.write(rows)
