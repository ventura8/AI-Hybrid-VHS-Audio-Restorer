"""WAV intermediates past 4 GiB: RF64 where the readers need it, plain RIFF where cathar needs it.

A RIFF WAV holds its sizes in 32 bits. Past 4 GiB of samples (3.38 h of stereo float at 44.1 kHz, 3.11 h at
48 kHz) ffmpeg's wav muxer, by default `-rf64 never`, and libsndfile's WAV writer both write 0xFFFFFFFF: ffmpeg
reads such a file to its end, but soundfile reads 536,870,911 frames and stops, so every stage that reads with
soundfile silently drops the tape's tail. Measured on a 3.6 h 48 kHz stereo float file (2026-12-04,
D:/ai_restore_work/v151_v2_confirm/WAV_RF64.md): 622,080,000 frames written, 536,870,911 read.

- ffmpeg writers take `ffmpeg_rf64_args(source, rate)`: nothing (today's bytes) when the output fits a RIFF WAV,
  `RF64_AUTO_ARGS` when it may not. `-rf64 auto` alone writes a 28-byte JUNK chunk into every WAV at any size,
  which would change the bytes of every small intermediate and of every cathar input.
- soundfile writers take `sf_format(frames, channels)`: "WAV" (today's bytes) under the limit, "RF64" past it.
- cathar cannot read RF64 and wraps its own sizes past 4 GiB: `modules/cathar_wav.py` routes around it.
"""

import json
import struct
import subprocess
from pathlib import Path

from .work_paths import absolute

RF64_AUTO_ARGS = ("-rf64", "auto")
RIFF_SIZE_MAX = 0xFFFFFFFF
# Room left for the header chunks in front of the samples (fmt, fact, LIST, PEAK): well over any writer's.
HEADER_ROOM = 1 << 20
# A writer that knows its length only roughly (a warp, a stitch with padded seams) passes its estimate: 2% over it
# still picks RF64 before the sizes can wrap.
ESTIMATE_SLACK = 1.02
SAMPLE_BYTES = {"FLOAT": 4, "DOUBLE": 8, "PCM_16": 2, "PCM_24": 3, "PCM_32": 4, "PCM_U8": 1, "PCM_S8": 1}


def sf_format(frames, channels, subtype="FLOAT"):
    """The soundfile container for about `frames` x `channels` samples of `subtype`: "WAV" (the bytes soundfile
    writes by default) while the sizes fit 32 bits, else "RF64"."""
    data_bytes = int(frames) * int(channels) * SAMPLE_BYTES.get(subtype, 4) * ESTIMATE_SLACK
    return "RF64" if data_bytes > RIFF_SIZE_MAX - HEADER_ROOM else "WAV"


# ffmpeg may widen a mono source (a pan to dual mono): never count fewer channels than this.
MIN_CHANNELS = 2
PROBE_TIMEOUT_S = 60


def _stream_seconds(streams, fmt):
    """The longest audio stream's duration, or the container's when no stream carries one."""
    durations = [float(stream["duration"]) for stream in streams if stream.get("duration") not in (None, "N/A")]
    return max(durations) if durations else float(fmt["duration"])


def _probe_seconds_channels(source, ffprobe):
    """`(seconds, channels)` of the widest audio stream of `source`, by ffprobe: the extraction maps no stream, so
    ffmpeg may pick any audio stream (often the most-channelled); the sizing takes the widest and the longest."""
    cmd = [ffprobe, "-v", "error", "-select_streams", "a", "-show_entries", "stream=channels,duration:format=duration"]
    path = absolute(source)
    if path.startswith("-"):
        raise ValueError(f"not a path: {path!r}")
    # The "file:" protocol prefix reads the same file and keeps the value from ever reading as an option.
    cmd += ["-of", "json", "-i", "file:" + path]
    data = json.loads(subprocess.check_output(cmd, timeout=PROBE_TIMEOUT_S).decode("utf-8", "replace"))
    streams = data.get("streams") or []
    channels = max(int(stream["channels"]) for stream in streams)
    return _stream_seconds(streams, data.get("format", {})), channels


def ffmpeg_rf64_args(source, rate, ffprobe="ffprobe"):
    """The ffmpeg wav muxer arguments for a float WAV at `rate` rendered from all of `source`: `()` (no JUNK chunk,
    today's bytes) while its sizes fit 32 bits by `sf_format`'s rule, `RF64_AUTO_ARGS` past it or when the source
    cannot be probed (a truncated tail costs more than a JUNK chunk)."""
    try:
        seconds, channels = _probe_seconds_channels(source, ffprobe)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return RF64_AUTO_ARGS
    frames = seconds * float(rate)
    return RF64_AUTO_ARGS if sf_format(frames, max(channels, MIN_CHANNELS)) == "RF64" else ()


def is_rf64(path):
    """Whether `path` starts with an RF64 header."""
    with open(path, "rb") as handle:
        return handle.read(4) == b"RF64"


def is_oversize(path):
    """Whether `path` is larger than a RIFF size field can hold."""
    return Path(path).stat().st_size > RIFF_SIZE_MAX


def data_layout(path):
    """`(data_offset, block_align)` of a RIFF/RF64 WAV, found by walking its chunks to `data`."""
    with open(path, "rb") as handle:
        handle.seek(12)
        block_align = 0
        while True:
            head = handle.read(8)
            if len(head) < 8:
                raise ValueError(f"{path}: no data chunk")
            name, size = head[:4], struct.unpack("<I", head[4:])[0]
            if name == b"data":
                return handle.tell(), block_align
            body_start = handle.tell()
            if name == b"fmt ":
                block_align = struct.unpack("<H", handle.read(14)[12:14])[0]
            handle.seek(body_start + size + (size & 1))


def frames_on_disk(path):
    """The whole frames between the data chunk's start and the end of the file (what a size-blind reader sees)."""
    offset, block_align = data_layout(path)
    if not block_align:
        raise ValueError(f"{path}: no fmt chunk before the data")
    return (Path(path).stat().st_size - offset) // block_align
