"""The DTW features' audio, read in blocks: `librosa.load(path, sr=rate, mono=True)` sample for sample.

`librosa.load` decodes a file whole before it mixes and resamples it, about 7.6 GB per file at 4 h of 44.1 kHz stereo.
Here each block is mixed to mono in float32 (the mean over channels, as librosa's) and fed to a soxr stream at the
same `soxr_hq` quality; soxr's stream gives the one-shot `soxr.resample` output exactly, and the result is cut or
zero-padded to librosa's `ceil(frames * rate / native)` samples. Peak memory is the 8192 Hz mono result plus one block.
"""

import importlib
import math

import numpy as np
import soundfile as sf

BLOCK = 1 << 18
QUALITY = "soxr_hq"


def fix_length(data, size):
    """`data` cut or zero-padded to `size` samples (librosa's `fix_length`)."""
    if len(data) >= size:
        return data[:size]
    return np.pad(data, (0, size - len(data)))


def _mono_blocks(handle):
    """`handle`'s float32 blocks mixed to mono."""
    for block in handle.blocks(blocksize=BLOCK, dtype="float32", always_2d=True):
        yield np.mean(block, axis=1) if block.shape[1] > 1 else block[:, 0]


def load_mono(path, rate):
    """`path` mixed to mono float32 at `rate` Hz, as `librosa.load(path, sr=rate, mono=True)[0]` returns it."""
    with sf.SoundFile(str(path)) as handle:
        native, frames = handle.samplerate, handle.frames
        if native == rate:
            return np.concatenate(list(_mono_blocks(handle)) or [np.zeros(0, np.float32)])
        stream = importlib.import_module("soxr").ResampleStream(native, rate, 1, dtype="float32", quality=QUALITY)
        parts = [stream.resample_chunk(mono) for mono in _mono_blocks(handle)]
    parts.append(stream.resample_chunk(np.zeros(0, np.float32), last=True))
    return fix_length(np.concatenate(parts), int(math.ceil(frames * float(rate) / native))).astype(np.float32)
