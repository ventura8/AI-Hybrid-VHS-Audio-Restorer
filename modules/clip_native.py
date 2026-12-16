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

Memory: each block is decoded one channel at a time (`pan`, a pure channel copy) as float32 (60 s at 96 kHz: 23 MB
of samples). Adjacent blocks also keep bounded context for the slope tests. Only the per-polarity summaries
(`declip_threshold.polarity_summary`) are combined across channels.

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

from . import config, declip_threshold, memory_guard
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
        memory_guard.reraise_unrecoverable(exc)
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
    except OSError as exc:
        memory_guard.reraise_unrecoverable(exc)
        return False


def _missing_sidecar(wav_path):
    """Only a genuinely absent mapping allows registration. Path.exists can hide OS failures."""
    try:
        sidecar(wav_path).stat()
    except FileNotFoundError:
        return True
    except OSError as exc:
        memory_guard.reraise_unrecoverable(exc)
    return False


def on_resume(wav_path, source_path):
    """On a resumed extraction under `declip_verdict: plateau`, registers a WAV that has no sidecar (a work dir from
    before the sidecar existed) while it is still the extraction of `source_path`: written after the source last
    changed. Otherwise nothing runs and the verdict falls back to the count as before."""
    if not _plateau_on() or not _missing_sidecar(wav_path):
        return
    if _extracted_after(wav_path, source_path):
        log_msg("    [Clip Verdict] Resumed extraction has no source mapping; registering it.")
        register(wav_path, source_path)


def _stream_index(value):
    """A nonnegative absolute stream index, or None for a registration whose probe failed."""
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError("Invalid source stream index")
    return value


def _read_sidecar(wav_path):
    """Derived WAVs intentionally have no mapping, even inside the job's work directory."""
    try:
        return json.loads(sidecar(wav_path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def _mapping(wav_path):
    """The source, stream and verified file identity from the sidecar, or None if stale or malformed."""
    try:
        entry = _read_sidecar(wav_path)
        if entry is None:
            return None
        identity = _identity(entry["source"])
        if identity != {"size": entry["size"], "mtime_ns": entry["mtime_ns"]}:
            return None
        return entry["source"], _stream_index(entry["stream"]), (identity["size"], identity["mtime_ns"])
    except OSError as exc:
        memory_guard.reraise_unrecoverable(exc)
        return None
    except (ValueError, KeyError, TypeError):
        return None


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


def _adjacent(spans, index, length, rate):
    """Only carry samples when the next window starts exactly where this decode ends."""
    if index + 1 == len(spans):
        return False
    start, duration = spans[index]
    return abs(start + duration - spans[index + 1][0]) < 1e-8 and length == round(duration * rate)


class _OpenRun:
    """Keep the original entrance and extrema while a flat run spans any number of contiguous windows."""

    def __init__(self, values, start, context):
        first = max(0, start - context)
        self.left = values[first:start].copy()
        self.width = 0
        self.low = np.inf
        self.high = -np.inf

    def extend(self, samples):
        if samples.size:
            self.width += len(samples)
            self.low = min(self.low, float(samples.min()))
            self.high = max(self.high, float(samples.max()))

    def finish(self, right, rate, summary):
        # The maximum suffices for the crest check. All distance tests use the original run length.
        stop = max(declip_threshold.CREST_SPAN, self.width)
        crest = np.concatenate((self.left, np.array([self.high], dtype=right.dtype), right[:stop]))
        start = len(self.left)
        _record(crest, (start, start + 1, self.low, self.width), rate, summary)


def _record(values, run, rate, summary):
    lo, hi, level, width = run
    if declip_threshold._steps_down(values, lo, hi, level, width):
        summary[1].append(level)
        if declip_threshold._clip_shaped(values, lo, hi, level, rate, width):
            summary[2].append(level)


class _Windows:
    """One polarity. Delay the scan by one slope window so both edges have context, even next to a block end."""

    def __init__(self, context):
        self.context = context
        self.cursor = 0
        self.summaries = []
        self.tail = np.empty(0, dtype=np.float32)
        self.pending = None

    def feed(self, block, rate, adjacent):
        if not adjacent and not self.tail.size:
            self.summaries.append(declip_threshold.polarity_summary(block, rate))
            return
        values = np.concatenate((self.tail, block)) if self.tail.size else block
        summary = (float(block.max()), [], [])
        stop = max(0, len(values) - self.context) if adjacent else len(values)
        self._scan(values, stop, rate, adjacent, summary)
        self.summaries.append(summary)
        self._retain(values, stop, adjacent)

    def _retain(self, values, stop, adjacent):
        """Retain left context for a run that began just before stop but has not reached CLIP_MIN_RUN yet."""
        self.cursor = min(stop, self.context + declip_threshold.CLIP_MIN_RUN) if adjacent else 0
        start = stop - self.cursor
        self.tail = values[start:].copy()

    def _scan(self, values, stop, rate, adjacent, summary):
        first = max(0, self.cursor - declip_threshold.CLIP_MIN_RUN)
        for lo, hi in declip_threshold._raw_flat_runs(values[first:stop]):
            self._run(values, (first + lo, first + hi), rate, adjacent and first + hi == stop, summary)

    def _run(self, values, bounds, rate, open_end, summary):
        lo, hi = bounds
        if self.pending is None:
            if not open_end:
                _record(values, (lo, hi, float(values[lo:hi].min()), hi - lo), rate, summary)
                return
            self.pending = _OpenRun(values, lo, self.context)
        else:
            lo = self.cursor
        self.pending.extend(values[lo:hi])
        if not open_end:
            self.pending.finish(values[hi:], rate, summary)
            self.pending = None


def _channel_summaries(source, stream, spans, channel, rate):
    """Run each contiguous group of analysis windows independently."""
    # The final width is unknown at entry. Even a run spanning every window cannot need more slope samples.
    frames = sum(round(duration * rate) for _start, duration in spans)
    context = max(declip_threshold.CREST_SPAN, int(declip_threshold.STEP_SHARE * frames) + 1)
    positive, negative = _Windows(context), _Windows(context)
    for index, span in enumerate(spans):
        values = decode_channel(source, stream, span, channel)
        if not values.size:
            raise ValueError("Empty native audio block")
        adjacent = _adjacent(spans, index, len(values), rate)
        values = declip_threshold._finite(values)
        positive.feed(values, rate, adjacent)
        negative.feed(-values, rate, adjacent)
        del values
    return positive.summaries, negative.summaries


def _summaries(source, stream, spans, channels, rate):
    """Per channel polarity, the plateau summaries of every block."""
    return [side for channel in range(channels) for side in _channel_summaries(source, stream, spans, channel, rate)]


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
    """The WAV and its mapping, or inside `tape` the tape's mapping. Retry an unresolved automatic stream pick."""
    for wav in (wav_path, *reversed(_TAPE)):
        mapping = _mapping(wav)
        if mapping is not None:
            source, stream, identity = mapping
            if stream is None:
                stream = default_audio_stream(source)
            return None if stream is None else (wav, source, stream, identity)
    return None


def native_clipped(wav_path):
    """The plateau verdict on the source of `wav_path` (or of the tape it derives from) read at its own rate, in the
    blocks the scanner reads of the extracted WAV, or None where it cannot be read there (the caller then counts)."""
    resolved = None if wav_path is None else _resolved(wav_path)
    if resolved is None:
        return None
    wav, source, stream, identity = resolved
    key = (source, stream, identity)
    if key in _VERDICTS:
        return _VERDICTS[key]
    verdict = _read_verdict(wav, source, stream)
    if verdict is not None:
        _VERDICTS[key] = verdict
    return verdict


def _read_verdict(wav, source, stream):
    try:
        import soundfile as sf

        info = sf.info(str(wav))
        return _native_verdict(source, stream, info.frames, info.samplerate)
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, subprocess.SubprocessError) as exc:
        memory_guard.reraise_unrecoverable(exc)
        log_msg(f"    [Clip Verdict] Source not read at its own rate ({exc}); counting clipped samples.", level="WARNING")
        return None
