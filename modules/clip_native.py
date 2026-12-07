"""`declip_verdict: plateau` read at the source's own rate (`modules/declip_threshold.py`, `plateau_clipped`).

The extraction resamples every source to the pipeline's 44.1 kHz (`processing._extract_audio_step`, `-ar`), and a
resampler turns a flat clip plateau into ripple that overshoots it (a 48 kHz clip at full scale reads about 1.06 after
it): on the extracted WAV the plateau search missed 48 kHz and 32 kHz clips at full scale and at 0.7. So the verdict
decodes the extraction's source with ffmpeg at its own rate, in the scanner's own bounded blocks (one up to 60 s,
or four evenly spaced 60 s blocks on a stream at least four blocks long), and searches that.

Where that read is impossible the verdict falls back to v1.5.1's `count` reading, never to "no clip": a WAV whose
source this run did not extract (`register` records it), a source ffprobe or ffmpeg cannot read, and a lossy coded
source (AAC, MP3, AC-3...), whose decoder rings around a clip just as a resampler does (a 44.1 kHz clip at 0.7 coded
to AAC 192k held no plateau).
"""

import json
import subprocess
from pathlib import Path

import numpy as np

from . import declip_threshold
from .utils import FFMPEG_BIN, FFPROBE_BIN, log_msg

BLOCK_S = 60
BLOCKS = 4
PROBE_TIMEOUT_S = 60
DECODE_TIMEOUT_S = 600
LOSSLESS = frozenset({"flac", "alac", "wavpack", "tta", "ape", "mlp", "truehd", "shorten"})
_SOURCES = {}


def _key(wav_path):
    return str(Path(wav_path).resolve())


def register(wav_path, source_path):
    """Records that `wav_path` was extracted from `source_path` in this run."""
    _SOURCES[_key(wav_path)] = str(source_path)


def source_of(wav_path):
    """The source `wav_path` was extracted from in this run, or None."""
    return None if wav_path is None else _SOURCES.get(_key(wav_path))


def lossless(codec):
    """True for a PCM or lossless codec, whose decode keeps a clip's plateau flat."""
    return codec.startswith("pcm_") or codec in LOSSLESS


def block_spans(frames, rate):
    """`(start_s, duration_s)` of the scanner's analysis blocks over a stream of `frames` at `rate`."""
    block = min(frames, rate * BLOCK_S)
    if frames < block * BLOCKS:
        return [(0.0, block / rate)]
    return [(round((frames - block) * index / (BLOCKS - 1)) / rate, block / rate) for index in range(BLOCKS)]


def _probe(source):
    """`(codec, channels)` of the source's first audio stream."""
    cmd = [FFPROBE_BIN, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name,channels", "-of", "json"]
    out = subprocess.run([*cmd, str(source)], capture_output=True, check=True, timeout=PROBE_TIMEOUT_S).stdout
    stream = json.loads(out)["streams"][0]
    return str(stream["codec_name"]), int(stream["channels"])


def _decode(source, span, channels):
    """The source's first audio stream over `span`, at its own rate, as float32 `(frames, channels)`."""
    start, duration = span
    cmd = [FFMPEG_BIN, "-v", "error", "-ss", f"{start:.6f}", "-t", f"{duration:.6f}", "-i", str(source)]
    cmd += ["-map", "0:a:0", "-acodec", "pcm_f32le", "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True, check=True, timeout=DECODE_TIMEOUT_S).stdout
    samples = np.frombuffer(out, dtype="<f4")
    return samples[: len(samples) // channels * channels].reshape(-1, channels)


def _native_signal(source, frames, rate):
    """The source's analysis blocks at its own rate, or None for a lossy codec."""
    codec, channels = _probe(source)
    if not lossless(codec):
        log_msg(f"    [Clip Verdict] {codec} source: a coded clip holds no plateau; counting clipped samples instead.")
        return None
    return np.concatenate([_decode(source, span, channels) for span in block_spans(frames, rate)])


def native_clipped(wav_path):
    """The plateau verdict on the source of `wav_path` read at its own rate, in the blocks the scanner reads of
    `wav_path`, or None where it cannot be read there (the caller then counts clipped samples)."""
    source = source_of(wav_path)
    if source is None:
        return None
    try:
        import soundfile as sf

        info = sf.info(str(wav_path))
        signal = _native_signal(source, info.frames, info.samplerate)
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, subprocess.SubprocessError) as exc:
        log_msg(f"    [Clip Verdict] Source not read at its own rate ({exc}); counting clipped samples.", level="WARNING")
        return None
    return None if signal is None else declip_threshold.plateau_clipped(signal)
