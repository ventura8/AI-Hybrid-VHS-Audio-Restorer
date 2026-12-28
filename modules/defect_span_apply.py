"""The defect map's event spans, read for the repairs that work only inside them.

Pass 1 writes a defect map (version 1)::

    {"version": 1, "sample_rate": int, "source_sha": str,
     "events": [{"type": "buzz" | "hum" | ..., "start": int, "end": int,
                 "channel": int | None, "severity": float, "meta": {}}]}

`start` and `end` are samples at `sample_rate` in the timeline of the file the repair reads (the caller maps a tape's
events onto a group file, as `two_pass.group_events` does for the repair events); `channel` None is every channel.
The map reaches a stage as `strategy["defect_map"]`, a dict or the path of its JSON file. A repair changes nothing
outside a span, and ramps its estimate in and out at the span's edges (`edge_ramp`), so a span never starts or stops
with a step.
"""

import itertools
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import soundfile as sf

from . import azimuth_shift
from .hygiene import atomic_target

# Version 2 added the "pump" event; the fields every reader uses are unchanged, so both are read.
MAP_VERSION = 2
MAP_VERSIONS = (1, 2)
# The subtracted estimate rises 0 -> 1 over this at a span's start and falls back at its end (the plan's 50-200 ms,
# "applying the analysis without seams"); a span shorter than twice it ramps over half its own length.
RAMP_S = 0.1
# What a repair may read either side of a span (its model's context); it writes only inside the span.
CONTEXT_S = 0.5
# A span longer than this is repaired block by block (each block with the same context either side), the blocks'
# estimates crossfaded over `BLOCK_OVERLAP_S`: an event map joins its 4 s spans without a bound, and a whole 3 h span
# read as float64 (with the hum fit's span-length arrays) wanted about 30 GB. A span this long or shorter is repaired
# whole, as before.
BLOCK_S = 60.0
BLOCK_OVERLAP_S = 1.0
# The working copy is written this many frames at a time, so memory stays bounded on an hours-long file.
COPY_BLOCK_FRAMES = 1 << 20


@dataclass(frozen=True)
class Span:
    """One event, in samples of the file being repaired, with the channels it covers."""

    start: int
    end: int
    channels: tuple
    severity: float = 0.0
    meta: dict = field(default_factory=dict)


def _from_path(value):
    """The map in the JSON file at `value`, None when it cannot be read."""
    try:
        return json.loads(Path(value).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load(strategy):
    """The defect map the strategy carries, or None when there is none or it is not version 1."""
    value = strategy.get("defect_map") if isinstance(strategy, dict) else None
    if isinstance(value, (str, Path)):
        value = _from_path(value)
    return azimuth_shift.shift_map(value, strategy) if _well_formed(value) else None


def _well_formed(value):
    """Whether `value` is a version 1 or 2 map with an event list and a sample rate."""
    if not isinstance(value, dict) or value.get("version") not in MAP_VERSIONS:
        return False
    return isinstance(value.get("events"), list) and _positive_rate(value.get("sample_rate"))


def _positive_rate(value):
    """Whether `value` reads as a positive sample rate (a non-numeric one does not)."""
    try:
        return int(value or 0) > 0
    except (TypeError, ValueError):
        return False


def _channels(event, channel_count):
    """The channels an event covers: its own, or all of them when it names none or one the file does not have."""
    channel = event.get("channel")
    if isinstance(channel, int) and 0 <= channel < channel_count:
        return (channel,)
    return tuple(range(channel_count))


def _bounds(event, scale, length):  # scale: (the file's rate, the map's rate)
    """The event's [start, end) in the file's samples, clipped to the file: the start floored and the end ceiled, as
    `event_repair` scales them, so a rescaled span never loses its edge samples."""
    (rate, map_rate), first, last = scale, float(event.get("start", 0)), float(event.get("end", 0))
    start = int(np.floor(first * rate / map_rate))
    end = int(np.ceil(last * rate / map_rate)) if last > first else start
    return max(0, start), min(length, end)


def spans(defect_map, kind, sample_rate, length, channel_count):
    """The map's events of `kind` as `Span`s in the file's samples, sorted, the empty ones left out."""
    if not defect_map:
        return []
    scale = (float(sample_rate), float(defect_map["sample_rate"]))
    events = [event for event in defect_map["events"] if _is_kind(event, kind)]
    return sorted(_non_empty(_span(event, scale, length, channel_count) for event in events), key=lambda span: (span.start, span.end))


def _non_empty(found):
    """The spans that hold at least one sample."""
    return [span for span in found if span.end > span.start]


def _is_kind(event, kind):
    """Whether `event` is an event of `kind`."""
    return isinstance(event, dict) and event.get("type") == kind


def _span(event, scale, length, channel_count):
    """One event as a `Span` in the file's samples (empty when it falls outside the file)."""
    start, end = _bounds(event, scale, length)
    meta = event.get("meta") if isinstance(event.get("meta"), dict) else {}
    return Span(start, end, _channels(event, channel_count), float(event.get("severity") or 0.0), meta)


def spans_in_file(defect_map, kind, wav):
    """`spans` of `kind` in the samples of the WAV at `wav`."""
    if not defect_map:
        return []
    info = sf.info(str(wav))
    return spans(defect_map, kind, info.samplerate, info.frames, info.channels)


def context_samples(wav, seconds=CONTEXT_S):
    """The context a repair reads either side of a span, in samples of the WAV at `wav`."""
    return int(round(seconds * sf.info(str(wav)).samplerate))


def edge_ramp(length, sample_rate, ramp_s=RAMP_S):
    """Weights 0 -> 1 -> 0 over a span of `length` samples: raised-cosine edges of `ramp_s`, flat between."""
    ramp = max(1, min(int(round(ramp_s * sample_rate)), length // 2))
    weights = np.ones(length)
    rise = 0.5 - 0.5 * np.cos(np.pi * (np.arange(ramp) + 0.5) / ramp)
    weights[:ramp] = rise
    weights[slice(length - ramp, length)] = rise[::-1]
    return weights


def ramp_slice(length, sample_rate, low, high, ramp_s=RAMP_S):
    """`edge_ramp(length, sample_rate, ramp_s)[low:high]`, without the span-length array."""
    ramp = max(1, min(int(round(ramp_s * sample_rate)), length // 2))
    rise = 0.5 - 0.5 * np.cos(np.pi * (np.arange(ramp) + 0.5) / ramp)
    index = np.arange(low, high)
    weights = np.ones(high - low)
    head, tail = index < ramp, index >= length - ramp
    weights[head] = rise[index[head]]
    weights[tail] = rise[length - 1 - index[tail]]
    return weights


def _channel_jobs(block, start, end, rate, span):
    """`estimate`'s arguments for each channel the span names, the span narrowed to that channel."""
    return [(block[:, channel], start, end, rate, replace(span, channels=(channel,))) for channel in span.channels]


def _estimated(estimate, jobs, mapper):
    """`estimate` over each job's arguments, in the jobs' order: by the builtin `map`, or a pool's."""
    return list(mapper(estimate, *zip(*jobs))) if jobs else []


def _patch_whole(handle, span, estimate, context, mapper=map):
    """Subtracts the ramped estimate inside one span of the open file, read whole; True when any channel changed."""
    low, high = max(0, span.start - context), min(handle.frames, span.end + context)
    handle.seek(low)
    block = handle.read(high - low, dtype="float64", always_2d=True)
    start, end = span.start - low, span.end - low
    weights = edge_ramp(end - start, handle.samplerate)
    changed = False
    for channel, found in zip(span.channels, _estimated(estimate, _channel_jobs(block, start, end, handle.samplerate, span), mapper)):
        if found is not None:
            block[start:end, channel] -= weights * found
            changed = True
    if changed:
        handle.seek(span.start)
        handle.write(block[start:end].astype(np.float32))
    return changed


def blocks(length, core, overlap):
    """`(keep_start, keep_stop)` per block of a span `length` long: `core` apart, neighbours overlapping by `overlap`."""
    half = overlap // 2
    return [(max(start - half, 0), min(start + core + half, length)) for start in range(0, length, core)]


def _read_block(source, span, keep, context):
    """`(block, first - low, last - low)`: one block's kept samples with `context` either side, read from the source."""
    first, last = span.start + keep[0], span.start + keep[1]
    low, high = max(0, first - context), min(source.frames, last + context)
    source.seek(low)
    return source.read(high - low, dtype="float64", always_2d=True), first - low, last - low


def _block_estimates(source, span, keeps, estimate, context, mapper=map):
    """`(source samples, estimate, changed)` per kept block ([n, channels], the estimate zero where none).

    Every block's channels go to `mapper` in one call, so a pool estimates them side by side; each block reads only
    the untouched source, so the order they are estimated in changes nothing.
    """
    reads = [_read_block(source, span, keep, context) for keep in keeps]
    jobs = itertools.chain.from_iterable(_channel_jobs(block, start, end, source.samplerate, span) for block, start, end in reads)
    values = _estimated(estimate, list(jobs), mapper)
    shares = _groups(values, len(span.channels))
    return [_assemble(block, start, end, span, share) for (block, start, end), share in zip(reads, shares)]


def _groups(items, size):
    """`items` in consecutive groups of `size` (the last may be shorter)."""
    starts = range(0, len(items), size)
    return [items[first:][:size] for first in starts]


def _assemble(block, start, end, span, values):
    """One block's `(source samples, estimate, changed)` from its channels' estimates."""
    found = np.zeros((end - start, block.shape[1]))
    changed = False
    for channel, value in zip(span.channels, values):
        if value is not None:
            found[:, channel] = value
            changed = True
    return block[start:end], found, changed


def _crossfaded(held, found):
    """`found` with its head crossfaded linearly from the previous block's `held` tail."""
    fade = min(len(held), len(found))
    ramp = np.linspace(0.0, 1.0, fade).reshape(-1, 1)
    found[:fade] = held[:fade] * (1.0 - ramp) + found[:fade] * ramp
    return found


def _patch_blocked(handle, source, span, estimate, context, mapper=map, width=1):
    """`_patch_whole` for a long span: each block's estimate read from the untouched source, crossfaded and written.

    `width` blocks are estimated per `mapper` call (a pool's worker count); they are written in order as before.
    """
    length = span.end - span.start
    pieces = blocks(length, int(round(BLOCK_S * handle.samplerate)), int(round(BLOCK_OVERLAP_S * handle.samplerate)))
    bounds = list(zip(pieces, [after[0] for after in pieces[1:]] + [length]))
    held, changed = np.zeros((0, handle.channels)), False
    for group in _groups(bounds, width):
        estimates = _block_estimates(source, span, [keep for keep, _ in group], estimate, context, mapper)
        held, any_channel = _write_group(handle, span, group, estimates, held)
        changed = changed or any_channel
    return changed


def _write_group(handle, span, group, estimates, held):
    """Writes a group of blocks in order; returns `(tail to hold, whether any block changed)`."""
    changed = False
    for bound, estimated in zip(group, estimates):
        held, any_channel = _write_block(handle, span, bound, estimated, held)
        changed = changed or any_channel
    return held, changed


def _write_block(handle, span, bound, estimated, held):
    """Writes one block's kept samples less its crossfaded, ramped estimate; returns `(tail to hold, changed)`."""
    (keep, next_start), (samples, found, any_channel) = bound, estimated
    found = _crossfaded(held, found)
    final = next_start - keep[0]
    weights = ramp_slice(span.end - span.start, handle.samplerate, keep[0], next_start).reshape(-1, 1)
    _write_channels(handle, span.start + keep[0], span.channels, samples[:final] - weights * found[:final])
    return found[final:], any_channel


def _write_channels(handle, position, channels, repaired):
    """Write the repaired channels without rolling back earlier patches on the others."""
    if len(channels) < handle.channels:
        # Another event may already have repaired the other channel in this block.
        handle.seek(position)
        current = handle.read(len(repaired), dtype="float64", always_2d=True)
        current[:, channels] = repaired[:, channels]
        repaired = current
    handle.seek(position)
    handle.write(repaired.astype(np.float32))


def _patch_span(handle, source, span, estimate, context, mapper=map, width=1):
    """One span patched whole, or block by block when it runs past `BLOCK_S`."""
    if span.end - span.start <= int(round(BLOCK_S * handle.samplerate)):
        return _patch_whole(handle, span, estimate, context, mapper)
    return _patch_blocked(handle, source, span, estimate, context, mapper, width)


def _working_copy(source, partial):
    """Writes the source's samples to `partial` in its own format and subtype, block by block, with no header chunks.

    libsndfile refuses read/write mode on a WAV whose header holds string data, and ffmpeg writes a LIST/INFO chunk
    (its ISFT encoder tag) into every WAV it makes, so a byte copy of an ffmpeg file could not be patched in place.
    The samples round-trip exactly: float64 holds every float32 and every integer PCM value.
    """
    source.seek(0)
    with sf.SoundFile(str(partial), "w", source.samplerate, source.channels, source.subtype, format=source.format) as copy:
        for block in source.blocks(blocksize=COPY_BLOCK_FRAMES, dtype="float64", always_2d=True):
            copy.write(block)
    source.seek(0)
    _check_frames(partial, source.frames)


class TruncatedCopyError(ValueError):
    """The working copy reads back fewer or more frames than its source: a stage failure, never an unrecoverable one."""


def _check_frames(partial, expected):
    """Raises `TruncatedCopyError` unless the copy's header reports `expected` frames (a plain WAV's 32-bit sizes
    overflow past 4 GB, which would silently truncate the repair's output)."""
    found = sf.info(str(partial)).frames
    if found != expected:
        raise TruncatedCopyError(f"working copy holds {found} frames, its source {expected}")


def patch(source_wav, target_wav, found_spans, estimate, context, mapper=map, width=1):
    """Writes `target_wav`: the source's own samples, less each span's ramped estimate; returns the spans changed.

    `estimate(signal, start, end, sample_rate, span)` reads one channel of the span with `context` samples either side
    (`signal[start:end]` is the span) and returns what to subtract over the span, or None to leave it. Every sample
    outside the spans, and every channel a span does not name, keeps the source's value. A span past `BLOCK_S` is
    estimated block by block (`_patch_blocked`), so memory stays bounded on a span hours long.
    """
    changed = 0
    with atomic_target(target_wav) as partial, sf.SoundFile(str(source_wav)) as source:
        _working_copy(source, partial)
        with sf.SoundFile(str(partial), "r+") as handle:
            for span in found_spans:
                changed += int(_patch_span(handle, source, span, estimate, context, mapper, width))
    return changed
