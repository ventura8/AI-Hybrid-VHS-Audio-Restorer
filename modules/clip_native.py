"""`declip_verdict: plateau` read at the source's own rate (`modules/declip_threshold.py`, `plateau_clipped`).

The extraction resamples every source to the pipeline's 44.1 kHz (`processing._extract_audio_step`, `-ar`), and a
resampler turns a flat clip plateau into ripple that overshoots it (a 48 kHz clip at full scale reads about 1.06 after
it): on the extracted WAV the plateau search missed 48 kHz and 32 kHz clips at full scale and at 0.7. So the verdict
decodes the extraction's source with ffmpeg at its own rate, in the scanner's own bounded blocks (one up to 60 s,
or four evenly spaced 60 s blocks on a stream at least four blocks long), and searches that.

The stream: the extraction passes no `-map`, so ffmpeg decodes its automatic pick (the default disposition, then the
most channels, then the first; `audio_gaps.default_audio_stream`). The verdict resolves that pick once, at extraction,
and maps it explicitly (`-map 0:<index>`); the extraction's command keeps its bytes.

The mapping is persisted in a sidecar beside the extracted WAV (`<wav>.clip_source.json`: the source's path, the
stream's index, the source's size and mtime), so a resumed work dir and a batch child read the same source as the
fresh run did. WAVs derived from the tape (two-pass's wow-corrected copy, its group and segment WAVs) inherit the
tape's verdict inside `tape(...)` instead of being read again.

Memory: each block is decoded one channel at a time (`pan`, a pure channel copy) as float32 and searched whole; the
per-polarity summaries (`declip_threshold.polarity_summary`) are combined across blocks and channels, so the extra
memory is one channel of one block (60 s at 96 kHz: 23 MB of samples) whatever the channel count.

Where that read is impossible the verdict falls back to v1.5.1's `count` reading, never to "no clip": a WAV with no
valid sidecar (or one whose source changed size or mtime), a source ffprobe or ffmpeg cannot read, and a lossy coded
source (AAC, MP3, AC-3...), whose decoder rings around a clip just as a resampler does (a 44.1 kHz clip at 0.7 coded
to AAC 192k held no plateau).
"""

import contextlib
import json
import subprocess
from pathlib import Path

import numpy as np

from . import config, declip_threshold
from .audio_gaps import default_audio_stream
from .utils import FFMPEG_BIN, FFPROBE_BIN, log_msg

BLOCK_S = 60
BLOCKS = 4
PROBE_TIMEOUT_S = 60
DECODE_TIMEOUT_S = 600
LOSSLESS = frozenset({"flac", "alac", "wavpack", "tta", "ape", "mlp", "truehd", "shorten"})
SIDECAR_SUFFIX = ".clip_source.json"
_VERDICTS = {}
_TAPE = []


def sidecar(wav_path):
    """The sidecar beside `wav_path` that names its source."""
    path = Path(wav_path)
    return path.with_name(path.name + SIDECAR_SUFFIX)


def _identity(source):
    stat = Path(source).stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def register(wav_path, source_path):
    """Records in a sidecar that `wav_path` was extracted from `source_path` (its default audio stream)."""
    try:
        entry = {"source": str(Path(source_path).resolve()), "stream": default_audio_stream(source_path)}
        entry.update(_identity(source_path))
        sidecar(wav_path).write_text(json.dumps(entry), encoding="utf-8")
    except OSError as exc:
        log_msg(f"    [Clip Verdict] Source mapping not written ({exc}).", level="WARNING")


def _plateau_on():
    return config.DECLIP_VERDICT == "plateau"


def on_extraction(wav_path, source_path):
    """After an extraction, `register` under `declip_verdict: plateau`; with any other verdict no ffprobe runs and no
    sidecar is written."""
    if _plateau_on():
        register(wav_path, source_path)


def _extracted_after(wav_path, source_path):
    """True when `wav_path` was written no earlier than `source_path` last changed (still its extraction)."""
    try:
        return Path(wav_path).stat().st_mtime_ns >= Path(source_path).stat().st_mtime_ns
    except OSError:
        return False


def on_resume(wav_path, source_path):
    """On a resumed extraction under `declip_verdict: plateau`, registers a WAV that has no sidecar (a work dir from
    before the sidecar existed) while it is still the extraction of `source_path`: written after the source last
    changed. Otherwise nothing runs and the verdict falls back to the count as before."""
    if not _plateau_on() or sidecar(wav_path).exists():
        return
    if _extracted_after(wav_path, source_path):
        log_msg("    [Clip Verdict] Resumed extraction has no source mapping; registering it.")
        register(wav_path, source_path)


def _mapping(wav_path):
    """`(source, stream)` from the sidecar of `wav_path` while its source is unchanged, else None."""
    try:
        entry = json.loads(sidecar(wav_path).read_text(encoding="utf-8"))
        unchanged = _identity(entry["source"]) == {"size": entry["size"], "mtime_ns": entry["mtime_ns"]}
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return (entry["source"], entry["stream"]) if unchanged else None


def source_of(wav_path):
    """The source `wav_path` was extracted from (its sidecar, source unchanged), or None."""
    mapping = None if wav_path is None else _mapping(wav_path)
    return None if mapping is None else mapping[0]


@contextlib.contextmanager
def tape(wav_path):
    """Inside it, a WAV with no sidecar of its own (one derived from the tape) takes the verdict of `wav_path`."""
    _TAPE.append(wav_path)
    try:
        yield
    finally:
        _TAPE.pop()


def lossless(codec):
    """True for a PCM or lossless codec, whose decode keeps a clip's plateau flat."""
    return codec.startswith("pcm_") or codec in LOSSLESS


def block_spans(frames, rate):
    """`(start_s, duration_s)` of the scanner's analysis blocks over a stream of `frames` at `rate`."""
    block = min(frames, rate * BLOCK_S)
    if frames < block * BLOCKS:
        return [(0.0, block / rate)]
    return [(round((frames - block) * index / (BLOCKS - 1)) / rate, block / rate) for index in range(BLOCKS)]


def _map(stream):
    return "0:a:0" if stream is None else f"0:{stream}"


def _probe(source, stream):
    """`(codec, channels, sample rate, offset_s)` of the source's mapped audio stream. The rate is None where the stream
    reports none (missing or `N/A`); `offset_s` is the stream's start against the container's (`stream_offset`)."""
    select = "a:0" if stream is None else str(stream)
    entries = "stream=codec_name,channels,sample_rate,start_time:format=start_time"
    cmd = [FFPROBE_BIN, "-v", "error", "-select_streams", select, "-show_entries", entries, "-of", "json"]
    out = json.loads(subprocess.run([*cmd, str(source)], capture_output=True, check=True, timeout=PROBE_TIMEOUT_S).stdout)
    entry = out["streams"][0]
    offset = stream_offset(entry.get("start_time"), out.get("format", {}).get("start_time"))
    return str(entry["codec_name"]), int(entry["channels"]), _reported_rate(entry.get("sample_rate")), offset


def _start_time(value):
    """A reported start time in seconds; 0 where it is missing, `N/A` or not a finite number."""
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return 0.0
    return seconds if np.isfinite(seconds) else 0.0


def stream_offset(stream_start, format_start):
    """Seconds from the container's start to the audio stream's first sample. An input `-ss` seeks from the
    container's start while `block_spans` places blocks from the stream's first sample (MPEG-PS, some MKV start the
    audio later), so every block is moved by this much."""
    return _start_time(stream_start) - _start_time(format_start)


def shifted(spans, offset):
    """`spans` moved by `offset` seconds, never before the container's start."""
    return [(max(0.0, start + offset), duration) for start, duration in spans]


def _reported_rate(value):
    """The stream's reported sample rate, or None where it reports none or not a number."""
    text = str(value or "").strip()
    return int(text) if text.isdigit() and int(text) > 0 else None


def decode_channel(source, stream, span, channel):
    """One channel of the source's mapped stream over `span`, at its own rate, as float32."""
    start, duration = span
    cmd = [FFMPEG_BIN, "-v", "error", "-ss", f"{start:.6f}", "-t", f"{duration:.6f}", "-i", str(source)]
    cmd += ["-map", _map(stream), "-af", f"pan=mono|c0=c{channel}", "-acodec", "pcm_f32le", "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True, check=True, timeout=DECODE_TIMEOUT_S).stdout
    return np.frombuffer(out, dtype="<f4")


def _summaries(source, stream, spans, channels, rate):
    """Per channel polarity, the plateau summaries of every block (`declip_threshold.polarity_summary`)."""
    found = {(channel, sign): [] for channel in range(channels) for sign in (1.0, -1.0)}
    for span in spans:
        for channel in range(channels):
            values = decode_channel(source, stream, span, channel)
            found[(channel, 1.0)].append(declip_threshold.polarity_summary(values, rate))
            values = -values
            found[(channel, -1.0)].append(declip_threshold.polarity_summary(values, rate))
            del values
    return found.values()


def _native_verdict(source, stream, frames, rate):
    """The plateau verdict on the source's analysis blocks at its own rate, or None for a lossy codec. `frames` and
    `rate` are the extracted WAV's, which place the blocks in seconds; the plateau hold reads the source's own rate,
    at which `decode_channel` returns the samples, or the WAV's where the stream reports none."""
    codec, channels, native, offset = _probe(source, stream)
    if not lossless(codec):
        log_msg(f"    [Clip Verdict] {codec} source: a coded clip holds no plateau; counting clipped samples instead.")
        return None
    summaries = _summaries(source, stream, shifted(block_spans(frames, rate), offset), channels, native or rate)
    return any(declip_threshold.summaries_clipped(polarity) for polarity in summaries)


def _resolved(wav_path):
    """`(wav, source, stream)`: `wav_path`'s own mapping, or inside `tape` the tape's; None without either."""
    for wav in (wav_path, *reversed(_TAPE)):
        mapping = _mapping(wav)
        if mapping is not None:
            return (wav, *mapping)
    return None


def native_clipped(wav_path):
    """The plateau verdict on the source of `wav_path` (or of the tape it derives from) read at its own rate, in the
    blocks the scanner reads of the extracted WAV, or None where it cannot be read there (the caller then counts)."""
    resolved = None if wav_path is None else _resolved(wav_path)
    if resolved is None:
        return None
    wav, source, stream = resolved
    key = (source, stream, json.dumps(_identity(source), sort_keys=True))
    if key not in _VERDICTS:
        _VERDICTS[key] = _read_verdict(wav, source, stream)
    return _VERDICTS[key]


def _read_verdict(wav, source, stream):
    try:
        import soundfile as sf

        info = sf.info(str(wav))
        return _native_verdict(source, stream, info.frames, info.samplerate)
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, subprocess.SubprocessError) as exc:
        log_msg(f"    [Clip Verdict] Source not read at its own rate ({exc}); counting clipped samples.", level="WARNING")
        return None
