"""cathar's SPADE declip on each channel of a stereo file at once, merged back sample for sample.

`cathar declip --method spade` runs on one thread at about 0.4x realtime on a clipped tape (84 of
89 minutes on a 32 min tape of the 2026-12-02 cathar batch). It treats the channels independently:
on clipped stereo excerpts the left and right files declipped on their own and stacked again hash
to the same samples as the whole-file declip (sha256 of the float32 samples, the proof recorded in
the audio-restoration-engine skill). So the two channels run as two processes side by side and the
output is unchanged; the wall time of the stage is about halved.

The split files and the per-channel outputs live beside the stage's output and are removed after
the merge; the stage's cache sidecar is the whole-file command's, so a finished declip is reused
either way.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf

from .process_owner import current, owned_by
from .utils import CATHAR_BIN, run_command_with_progress


def channel_count(wav_path):
    """The file's channel count, 1 when it cannot be read (the whole-file path then runs)."""
    try:
        return int(sf.info(str(wav_path)).channels)
    except (OSError, RuntimeError, ValueError):
        return 1


def _part(tmp_wav, kind, index):
    return tmp_wav.with_name(f"{tmp_wav.stem}.{kind}{index}.wav")


def _split(input_wav, tmp_wav):
    """One mono float file per channel beside the stage's tmp output; returns their paths and the sample rate."""
    audio, rate = sf.read(str(input_wav), dtype="float32", always_2d=True)
    parts = []
    for index in range(audio.shape[1]):
        path = _part(tmp_wav, "in", index)
        sf.write(str(path), audio[:, index], rate, subtype="FLOAT")
        parts.append(path)
    return parts, rate


def _declip_one(cmd_args, part, out, total_duration, owner):
    """Declips one channel; its command is tagged with `owner`, the caller's, so an abort of the caller kills it."""
    with owned_by(owner):
        return _run_declip(cmd_args, part, out, total_duration)


def _run_declip(cmd_args, part, out, total_duration):
    cmd = [CATHAR_BIN] + list(cmd_args) + [str(part), "-o", str(out), "--no-banner"]
    run_command_with_progress(cmd, description=f"Cathar Declip ({part.stem[-3:]})", total_duration=total_duration)
    return out


def _merge(outputs, rate, tmp_wav):
    channels = [sf.read(str(path), dtype="float32")[0] for path in outputs]
    sf.write(str(tmp_wav), np.stack(channels, axis=1), rate, subtype="FLOAT")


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
            list(pool.map(lambda pair: _declip_one(cmd_args, pair[0], pair[1], total_duration, owner), zip(parts, outputs)))
        _merge(outputs, rate, tmp_wav)
    finally:
        _remove(parts + outputs)
    return tmp_wav
