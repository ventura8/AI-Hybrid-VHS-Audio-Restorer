"""cathar's SPADE declip on each channel of a stereo file at once, merged back sample for sample.

`cathar declip --method spade` runs on one thread at about 0.4x realtime on a clipped tape (84 of
89 minutes on a 32 min tape of the 2026-12-02 cathar batch). It treats the channels independently:
on clipped stereo excerpts the left and right files declipped on their own and stacked again hash
to the same samples as the whole-file declip (sha256 of the float32 samples, the proof recorded in
the audio-restoration-engine skill). So the two channels run as two processes side by side and the
output is unchanged; the wall time of the stage is about halved.

The split files and the per-channel outputs live beside the stage's output and are removed after
the merge; the stage's cache sidecar is the whole-file command's, so a finished declip is reused
either way. The split and the merge stream `wav_blocks.BLOCK` frames at a time, so the stage never
holds a whole tape (a four-hour stereo file is about 11 GB as float32); the files they write hold
the samples, and the bytes, the whole-file `sf.read` / `sf.write` wrote. When one channel's
process fails, its sibling's is killed rather than left to run on for an hour.
"""

import contextlib
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait

import numpy as np
import soundfile as sf

from .process_owner import current, owned_by
from .process_watchdog import kill_process_tree
from .utils import CATHAR_BIN, run_command_with_progress, running_processes
from .wav_blocks import BLOCK

# How often a failed declip re-kills a sibling that was still starting when the first kill ran.
KILL_POLL_S = 0.2


def channel_count(wav_path):
    """The file's channel count, 1 when it cannot be read (the whole-file path then runs)."""
    try:
        return int(sf.info(str(wav_path)).channels)
    except (OSError, RuntimeError, ValueError):
        return 1


def _part(tmp_wav, kind, index):
    return tmp_wav.with_name(f"{tmp_wav.stem}.{kind}{index}.wav")


def _split(input_wav, tmp_wav):
    """One mono float file per channel beside the stage's tmp output, block by block; returns their paths and the rate."""
    with sf.SoundFile(str(input_wav)) as reader, contextlib.ExitStack() as stack:
        parts = [_part(tmp_wav, "in", index) for index in range(reader.channels)]
        writers = [stack.enter_context(_float_writer(path, reader.samplerate, 1)) for path in parts]
        for block in reader.blocks(blocksize=BLOCK, dtype="float32", always_2d=True):
            for index, writer in enumerate(writers):
                writer.write(block[:, index])
        return parts, reader.samplerate


def _float_writer(path, rate, channels):
    return sf.SoundFile(str(path), "w", rate, channels, "FLOAT", format="WAV")


def _declip_one(cmd_args, part, out, total_duration, owner):
    """Declips one channel; its command is tagged with `owner`, the caller's, so an abort of the caller kills it."""
    with owned_by(owner):
        return _run_declip(cmd_args, part, out, total_duration)


def _run_declip(cmd_args, part, out, total_duration):
    cmd = [CATHAR_BIN] + list(cmd_args) + [str(part), "-o", str(out), "--no-banner"]
    run_command_with_progress(cmd, description=f"Cathar Declip ({part.stem[-3:]})", total_duration=total_duration)
    return out


def _merge(outputs, rate, tmp_wav):
    """The per-channel outputs interleaved into `tmp_wav`, block by block; outputs of unequal length are refused."""
    with contextlib.ExitStack() as stack:
        readers = _equal_length([stack.enter_context(sf.SoundFile(str(path))) for path in outputs])
        writer = stack.enter_context(_float_writer(tmp_wav, rate, len(readers)))
        for blocks in zip(*(reader.blocks(blocksize=BLOCK, dtype="float32") for reader in readers)):
            writer.write(np.stack(blocks, axis=1))


def _equal_length(readers):
    if len({reader.frames for reader in readers}) != 1:
        raise ValueError("cathar declip: the channels' outputs differ in length")
    return readers


def _remove(paths):
    for path in paths:
        path.unlink(missing_ok=True)


def declip_channels(cmd_args, input_wav, tmp_wav, total_duration=None):
    """Declips every channel of `input_wav` concurrently and writes the merged result to `tmp_wav`."""
    parts, rate = _split(input_wav, tmp_wav)
    outputs = [_part(tmp_wav, "out", index) for index in range(len(parts))]
    owner = current()
    try:
        with ThreadPoolExecutor(max_workers=len(parts)) as pool:
            futures = [pool.submit(_declip_one, cmd_args, part, out, total_duration, owner) for part, out in zip(parts, outputs)]
            _settle(futures, parts)
        _merge(outputs, rate, tmp_wav)
    finally:
        _remove(parts + outputs)
    return tmp_wav


def _settle(futures, parts):
    """Waits for every channel; on the first failure kills the siblings' commands until they end, then raises it."""
    done, pending = wait(futures, return_when=FIRST_EXCEPTION)
    failed = next((future.exception() for future in done if future.exception() is not None), None)
    if failed is None:
        return
    while pending:
        _kill_channels(parts)
        pending = wait(pending, timeout=KILL_POLL_S).not_done
    raise failed


def _kill_channels(parts):
    """Kills, with their trees, the running commands that read one of `parts`."""
    names = {str(part) for part in parts}
    for process in running_processes():
        if names.intersection(map(str, getattr(process, "args", None) or ())):
            kill_process_tree(process.pid)
