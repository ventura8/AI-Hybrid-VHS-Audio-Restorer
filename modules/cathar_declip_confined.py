"""cathar's declip run only where the file clips (`cathar_declip_confined`), sample for sample the whole-file declip.

`cathar declip --method spade --threshold T` keeps every sample under the absolute level T (cathar 0.8.0, 2026-12-08:
a 3 s file with no sample at T, one sample a float32 step under it, came back equal to its input in float32 at 44.1
and 48 kHz, mono and stereo), and a chunk cut at a multiple of 256 samples from the file's start with no sample at or
over T within 1 s of the cut declips to the whole file's samples (`modules/cathar_declip_chunks.py`). So under
`cathar_declip_mode: always` with the fixed threshold the declip input is scanned for samples at or over float32(T)
(`cathar_declip_chunks.scan_clips`): with none the input is copied through and cathar does not run; otherwise cathar
runs only on the 256-aligned chunks reaching 1 s past each clipped run (`cathar_spans.cut_bounds`, overlapping chunks
merged), through the declip's own runner, and only the chunk samples at or over T are written back over the copy.
A file clipped everywhere becomes one chunk, the whole file. The identity is proven on synthetic stereo files
(`tests/unit/test_cathar_declip_confined_identity.py`) and on real tapes (docs/configuration.md), so the key is on.
"""

import numpy as np
import soundfile as sf

from . import cathar_declip_chunks, cathar_spans, wav_blocks, wav_rf64
from .declip_threshold import declips_with_spade

# Frames read per block while the declip input is scanned.
SCAN_BLOCK = 1 << 20


def clipped_runs(clips):
    """`[(start, stop)]` runs of consecutive indices in the sorted `clips`."""
    if clips.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(clips) > 1)
    starts = np.concatenate(([clips[0]], clips[breaks + 1]))
    stops = np.concatenate((clips[breaks], [clips[-1]])) + 1
    return [(int(lo), int(hi)) for lo, hi in zip(starts, stops)]


def chunk_bounds(clips, total, rate):
    """The `(lo, hi)` chunks declip runs on: each run widened by 1 s, cut on the 256 grid, overlaps merged."""
    chunks = []
    for span in clipped_runs(clips):
        lo, hi = cathar_spans.cut_bounds(span, total, rate, "declip")
        if chunks and lo <= chunks[-1][1]:
            chunks[-1] = (chunks[-1][0], max(hi, chunks[-1][1]))
        else:
            chunks.append((lo, hi))
    return chunks


def _write_chunk(audio, part, lo, hi):
    """Stream even a whole-tape span into a container large enough for it."""
    fmt = wav_rf64.sf_format(hi - lo, audio.channels)
    with sf.SoundFile(part, "w", audio.samplerate, audio.channels, "FLOAT", format=fmt) as writer:
        audio.seek(lo)
        for start in range(lo, hi, wav_blocks.BLOCK):
            writer.write(wav_blocks.read_exact(audio, min(wav_blocks.BLOCK, hi - start)))


def _splice_chunk(audio, out, lo, hi, threshold):
    with sf.SoundFile(out) as repaired:
        if (repaired.frames, repaired.channels, repaired.samplerate) != (hi - lo, audio.channels, audio.samplerate):
            raise ValueError("cathar declip returned a chunk of the wrong length, channel count or rate")
        for start in range(lo, hi, wav_blocks.BLOCK):
            count = min(wav_blocks.BLOCK, hi - start)
            block = wav_blocks.read_exact(repaired, count)
            audio.seek(start)
            original = wav_blocks.read_exact(audio, count)
            wav_blocks.write_rows(audio, start, splice(original, block, threshold))


def _declip_chunk(runner, call, audio, span, threshold):
    """Run the entire aligned span once, streaming the transfer and the masked splice."""
    cmd_args, tmp_wav, task_desc = call
    part, out = tmp_wav.with_name(f"{tmp_wav.stem}.clip_part.wav"), tmp_wav.with_name(f"{tmp_wav.stem}.clip_out.wav")
    try:
        _write_chunk(audio, part, *span)
        runner(cmd_args, part, out, task_desc, None)
        _splice_chunk(audio, out, *span, threshold)
    finally:
        part.unlink(missing_ok=True)
        out.unlink(missing_ok=True)


def splice(chunk, repaired, threshold):
    """`chunk` with `repaired` written on the samples at or over float32 `threshold` (every other sample kept)."""
    level = np.nextafter(np.float32(threshold), np.float32(0.0))
    return np.where(np.abs(chunk) >= level, repaired, chunk)


def run(runner, threshold, call, input_wav):
    """The confined declip of `input_wav` into `call`'s `tmp_wav` (`call` is `(cmd_args, tmp_wav, task_desc)`);
    returns the chunks it ran on."""
    clips, total, rate = cathar_declip_chunks.scan_clips(input_wav, threshold, SCAN_BLOCK)
    wav_blocks.copy_float(input_wav, call[1])
    chunks = chunk_bounds(clips, total, rate)
    if chunks:
        with sf.SoundFile(str(call[1]), "r+") as out:
            for span in chunks:
                _declip_chunk(runner, call, out, span, threshold)
    return chunks


def confined(runner, threshold):
    """A `_run_cathar_step` runner that declips `input_wav` with `runner` only around its clipped runs (`run`)."""
    if not declips_with_spade():
        return runner  # no identity is proven for another method

    def _runner(cmd_args, input_wav, tmp_wav, task_desc, _total_duration=None):
        run(runner, threshold, (cmd_args, tmp_wav, task_desc), input_wav)

    return _runner
