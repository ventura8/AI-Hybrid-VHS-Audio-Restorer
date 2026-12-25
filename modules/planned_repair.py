"""The base the planned hiss versions are cut from: the finished safe version with its damaged dropouts filled.

Only a dropout pass 1 mapped and the source shows as damage (`verified_dropouts.damaged`) is repaired, by the verified
repair (`verified_repair.repair_array`), on bounded windows of the finished audio. The safe version itself is never
changed, so a region that keeps it ships exactly what one pass ships, and outside the repaired spans the base holds its
samples unchanged.
"""

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from . import (
    defect_audibility,
    defect_impulses,
    event_repair,
    gap_similarity,
    two_pass_maps,
    verified_cache,
    verified_dropouts,
    verified_mutes,
    verified_repair,
    verified_window,
    wav_blocks,
)
from .ear import pair_alignment, source_profile
from .hygiene import atomic_target
from .utils import log_msg

NAME = "repaired.wav"


def damaged_dropouts(original, folder):
    """Pass 1's map cut to the dropouts that are damage on `original`, or None without one. `folder` is the tape's
    two-pass folder. None too with the wow correction on: its renders read another timeline than the map's."""
    tape_map = event_repair.read_map(folder.parent)
    if tape_map is None or two_pass_maps.tape_warp(folder) is not None:
        return None
    events = _damage(original, tape_map)
    return {**tape_map, "events": events} if events else None


def _damage(original, tape_map):
    """The map's dropouts that are damage on `original`."""
    mapped = [event for event in tape_map["events"] if event["type"] == "dropout"]
    with sf.SoundFile(str(original)) as handle:
        return [_proven(event) for event in mapped if _damaged(event, handle, tape_map)]


def _proven(event):
    return {**event, "meta": {**(event.get("meta") or {}), verified_dropouts.PROVEN: True}}


def _damaged(event, handle, tape_map):
    """`verified_dropouts.damaged` on the few samples of the tape around `event`."""
    rate = handle.samplerate
    start, stop = (round(event[edge] * rate / tape_map["sample_rate"]) for edge in ("start", "end"))
    if stop - start > verified_mutes.max_samples(rate):
        return False
    low, high = max(0, start - rate), min(handle.frames, stop + rate)
    handle.seek(low)
    window = handle.read(high - low, dtype="float32", always_2d=True)
    return verified_dropouts.damaged({**event, "start": start - low, "end": stop - low}, window, rate)


def stamp(found):
    """What `base` depends on besides the safe version's own bytes."""
    return (verified_cache.REVISION, [(event["start"], event["end"], event.get("channel")) for event in found["events"]]) if found else None


def channel_lags(original, safe):
    """Per-channel lag (samples at `safe`'s rate, `None` when unknown) of `safe` behind `original`, read in bounded spans."""
    state = source_profile.channel_state_file(original)
    with sf.SoundFile(str(original)) as src, sf.SoundFile(str(safe)) as out:
        common = min(int(src.frames * out.samplerate // src.samplerate), out.frames)
        if common < pair_alignment.MIN_SPAN_SAMPLES:
            return (None,) * out.channels
        return tuple(_channel_lag(src, out, channel, common, state) for channel in range(out.channels))


def _channel_lag(src, out, channel, common, state):
    """Lag of `out`'s `channel` behind its matching source channel, or `None` when abstained."""
    source_channel = _source_channel(src.channels, out.channels, channel)
    lag = _measure_lag(src, out, (source_channel, channel), common, state)
    if lag is not None:
        return lag
    mirrored = _mirrored_channel(src.channels, out.channels, channel, state)
    return None if mirrored is None else _measure_lag(src, out, (mirrored, channel), common, state)


def _source_channel(src_channels, out_channels, channel):
    if out_channels == 1 and src_channels > 1:
        return None
    return 0 if src_channels == 1 else channel


def _mirrored_channel(src_channels, out_channels, channel, state):
    dead = state.get("dead_channel")
    if (src_channels, out_channels) != (2, 2) or dead is None:
        return None
    return 1 - channel if (dead == "left") == (channel == 0) else None


def _measure_lag(src, out, channels, common, state):
    """Streamed `pair_alignment.gcc_alignment` for one `(source_channel, out_channel)` pair."""
    src_ch, out_ch = channels
    out_rate = int(out.samplerate)
    length = min(pair_alignment.span_length(out_rate), common)
    starts = _loud_starts(src, src_ch, state, (out_rate, length, common))
    peaks = [_span_peak(src, out, (src_ch, out_ch), (start, length), state) for start in starts]
    return _vote_lag([peak for peak in peaks if peak is not None], len(starts))


def _loud_starts(src, src_ch, state, timing):
    """Up to `SPANS` loudest non-overlapping starts of `length` in `[0, common)` at `out_rate`."""
    out_rate, length, common = timing
    hop = max(1, length // 2)
    blocks = (common - length) // hop + 2 if common >= length else 0
    if blocks < 2:
        return []
    energies = _half_span_energies(src, src_ch, state, (blocks, hop, out_rate))
    return _pick_starts(energies[:-1] + energies[1:], hop, length)


def _half_span_energies(src, src_ch, state, grid):
    """Sum of squares of each of `blocks` half-spans of `hop` (at `out_rate`) on `src`."""
    blocks, hop, out_rate = grid
    ratio = src.samplerate / float(out_rate)
    src_hop = max(1, int(round(hop * ratio)))
    step = max(1, wav_blocks.BLOCK // src_hop)
    energies = np.zeros(blocks, dtype=np.float64)
    for first in range(0, blocks, step):
        _fill_energies(src, src_ch, state, (first, min(step, blocks - first), hop, ratio), energies)
    return energies


def _fill_energies(src, src_ch, state, window, energies):
    first, count, hop, ratio = window
    edges = np.minimum(src.frames, np.round(np.arange(first, first + count + 1) * hop * ratio).astype(int))
    data = _channel_values(wav_blocks.read_rows(src, int(edges[0]), int(edges[-1])), src_ch, state).astype(np.float64)
    centred = data - (float(np.mean(data)) if len(data) else 0.0)
    squares = np.cumsum(np.concatenate(([0.0], centred**2)))
    offsets = edges - edges[0]
    energies[slice(first, first + count)] = squares[offsets[1:]] - squares[offsets[:-1]]


def _apart(chosen, start, length):
    return all(abs(start - other) >= length for other in chosen)


def _pick_starts(energies, hop, length):
    chosen = []
    for index in np.argsort(-energies, kind="stable")[: np.count_nonzero(energies > 0.0)]:
        start = int(index) * hop
        if _apart(chosen, start, length):
            chosen.append(start)
        if len(chosen) == pair_alignment.SPANS:
            break
    return sorted(chosen)


def _channel_values(rows, channel, state):
    return source_profile.profile_mono(rows, state) if channel is None else rows[:, channel]


def _span_peak(src, out, channels, span, state):
    """`pair_alignment.span_peak` on one `(start, length)` span (at `out`'s rate), resampling `src` if rates differ."""
    src_ch, out_ch = channels
    start, length = span
    src_rate, out_rate = int(src.samplerate), int(out.samplerate)
    if src_rate == out_rate:
        ref = _channel_values(wav_blocks.read_rows(src, start, start + length), src_ch, state)
        target = wav_blocks.read_rows(out, start, start + length)[:, out_ch]
        return pair_alignment.span_peak(ref, target, out_rate)
    return _resampled_span_peak(src, out, (src_ch, out_ch), (start, length), state)


def _resampled_span_peak(src, out, channels, span, state):
    """`span_peak` when `src` and `out` differ in sample rate, snapped to an exact shared sample grid."""
    src_ch, out_ch = channels
    start, length = span
    common = gcd(int(src.samplerate), int(out.samplerate))
    unit_src, unit_out = int(src.samplerate) // common, int(out.samplerate) // common
    tick = start // unit_out
    start_out, start_src = tick * unit_out, tick * unit_src
    pad_units = max(2, (32 + unit_out - 1) // unit_out)
    lo_src = max(0, start_src - pad_units * unit_src)
    hi_src = min(src.frames, start_src + ((length + unit_out - 1) // unit_out + pad_units) * unit_src)
    raw = _channel_values(wav_blocks.read_rows(src, lo_src, hi_src), src_ch, state)
    trim = ((start_src - lo_src) // unit_src) * unit_out
    ref = resample_poly(raw, unit_out, unit_src)[slice(trim, trim + length)]
    target = wav_blocks.read_rows(out, start_out, start_out + len(ref))[:, out_ch]
    return pair_alignment.span_peak(ref[: len(target)], target, int(out.samplerate))


def _needed_spans(counted, spans):
    floor = pair_alignment.MIN_AGREE if spans > 1 else 1
    return max(floor, (counted + 1) // 2)


def _vote_lag(peaks, spans):
    """The integer lag the spans agree on, or None when the vote abstains."""
    counted = pair_alignment.counted_peaks(peaks)
    if not counted:
        return None
    agreeing = pair_alignment.agreeing_peaks(counted, None)
    if len(agreeing) < _needed_spans(len(counted), spans):
        return None
    return int(round(float(np.median([peak.lag for peak in agreeing]))))


def base(safe, found, lag, folder):
    """`safe` with the dropouts of `found` filled, written to `folder`; `safe` when there is none or none is heard.

    `lag` is how many of its samples `safe` runs behind the source: an int for every channel, a per-channel sequence
    with `None` for any channel whose delay is unknown, or `None` when unknown.
    """
    if not found:
        return safe
    info = sf.info(str(safe))
    rate, frames, channels = int(info.samplerate), int(info.frames), int(info.channels)
    events = _placed_events(found, _channel_delays(lag, channels), rate, frames)
    if not events:
        return safe
    patches, kept = _repair_clusters(safe, _clusters(events, rate, frames), rate, _file_offset_db(safe), found["version"])
    log_msg(f"    [Two-pass] Damaged dropouts: {len(found['events'])} on the tape, {kept} filled for the planned hiss versions.")
    return _write_patched(safe, Path(folder) / NAME, patches) if patches else safe


def _known_int(value):
    return int(value) if isinstance(value, (int, np.integer)) and not isinstance(value, bool) else None


def _channel_delays(lag, channels):
    """Per-channel integer lags of length `channels`, each entry `None` when unknown."""
    scalar = _known_int(lag)
    if scalar is not None:
        return (scalar,) * channels
    if lag is None or len(lag) != channels:
        return (None,) * channels
    return tuple(map(_known_int, lag))


def _placed_events(found, delays, rate, frames):
    """`found`'s dropouts placed on `safe`'s timeline per channel, refusing any over the mute limit or without a delay."""
    ratio = rate / float(found["sample_rate"])
    limit = verified_mutes.max_samples(rate)
    return [placed for event in found["events"] for placed in _place_event(event, delays, (ratio, frames, limit))]


def _place_event(event, delays, bounds):
    """One event placed on its channel(s), or empty when too long or its channel's delay is unknown."""
    channel = event.get("channel")
    if channel is None:
        return _place_shared(event, delays, bounds)
    index = _known_int(channel)
    return _shifted_event(event, index, delays[index], bounds) if index is not None and 0 <= index < len(delays) else []


def _place_shared(event, delays, bounds):
    if None in delays:
        return []
    if len(set(delays)) == 1:
        return _shifted_event(event, None, delays[0], bounds)
    placed = []
    for index, delay in enumerate(delays):
        placed.extend(_shifted_event(event, index, delay, bounds))
    return placed


def _shifted_event(event, channel, delay, bounds):
    ratio, frames, limit = bounds
    if delay is None or round((event["end"] - event["start"]) * ratio) > limit:
        return []
    start = max(0, round(event["start"] * ratio) + delay)
    stop = min(frames, round(event["end"] * ratio) + delay)
    return [{**event, "channel": channel, "start": start, "end": stop}] if stop > start else []


def _file_offset_db(path):
    """`verified_repair._offset_db` streamed block by block, bit-identical to reading the whole file."""
    powers = []
    with sf.SoundFile(str(path)) as handle:
        for block in handle.blocks(blocksize=wav_blocks.BLOCK, dtype="float32", always_2d=True):
            powers.append(defect_audibility.frame_powers(block))
    merged = np.concatenate(powers) if powers else np.empty(0, dtype=np.float64)
    return defect_audibility.spl_offset_db(defect_audibility.loud_power(merged))


def _window_for(event, rate, frames):
    """AR-frame-aligned `(lo, hi)` covering the repair window, the copy search and the settle context."""
    copy_margin = round(2 * gap_similarity.SIMILARITY_CONTEXT_S * rate)
    low_w, high_w = verified_window.bounds(event, rate, frames)
    lo = max(0, min(low_w, int(event["start"]) - copy_margin))
    hi = min(frames, max(high_w, int(event["end"]) + copy_margin))
    ar = defect_impulses.AR_FRAME
    return (lo // ar) * ar, min(frames, -(-hi // ar) * ar)


def _clusters(events, rate, frames):
    """Merge events whose repair windows overlap into `(lo, hi, [events])` clusters."""
    items = sorted(((*_window_for(event, rate, frames), event) for event in events), key=lambda item: item[0])
    groups = []
    for lo, hi, event in items:
        if groups and lo < groups[-1][1]:
            groups[-1] = (groups[-1][0], max(groups[-1][1], hi), groups[-1][2] + [event])
        else:
            groups.append((lo, hi, [event]))
    return groups


def _local_map(events, lo, rate, offset_db, version):
    return {
        "version": version,
        "sample_rate": rate,
        "events": [verified_window.remap(event, lo) for event in events],
        verified_repair.OFFSET_DB_KEY: offset_db,
        verified_repair.RECOVER_MUTES_KEY: False,
    }


def _repair_clusters(safe, clusters, rate, offset_db, version):
    """`(patches, kept)`: repaired `(file_start, rows)` slices for each cluster that changed."""
    patches, kept = [], 0
    with sf.SoundFile(str(safe)) as handle:
        for lo, hi, events in clusters:
            window = wav_blocks.read_rows(handle, lo, hi)
            repaired, count = verified_repair.repair_array(window, rate, _local_map(events, lo, rate, offset_db, version))
            kept += count
            patch = _changed_patch(window, repaired, lo)
            if patch is not None:
                patches.append(patch)
    return patches, kept


def _changed_patch(window, repaired, lo):
    """`(file_start, rows)` covering only the samples `repaired` changed from `window`, or None."""
    changed = np.flatnonzero(np.any(repaired != window, axis=1))
    if not len(changed):
        return None
    first, last = int(changed[0]), int(changed[-1]) + 1
    return lo + first, np.array(repaired[first:last], dtype=np.float32, copy=True)


def _write_patched(safe, target, patches):
    """Stream-copy `safe` to `target` as 32-bit float and write `patches` in place, atomically."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with atomic_target(target, unique=True) as partial:
        wav_blocks.copy_float(safe, partial)
        with sf.SoundFile(str(partial), "r+") as handle:
            for start, rows in patches:
                wav_blocks.write_rows(handle, start, rows)
    return target
