"""Clipped runs and dropouts for the defect map (`modules/defect_map.py`).

Clipping is pass 1's plateau rule (`vhs_analysis`: samples at the channel's own peak, on a channel that reaches
`CLIP_MIN_PEAK`) at sample level, per polarity: a clipped run is `CLIP_MIN_RUN` or more consecutive samples within
`CLIP_FLAT` (0.2%) of that polarity's whole-file extreme, whose depth reaches `CLIP_MIN_DEPTH_DB`. A smooth crest
stays that flat for three samples only under about 300 Hz, only at the file's own peak, and then reads almost no
depth. Its depth is how far the waveform would have gone past the
ceiling: a parabola through the run's edges, whose slope `s` and run length `L` put its top `s * L / 4` over it.

A dropout is where the tape loses its hiss too (pass 1's rule, `vhs_segments.dropout_rows`, at 1 ms frames):
`DROPOUT_MIN_FRAMES` or more frames whose level falls `DROPOUT_DEPTH_DB` under the 10th percentile of the 20 ms levels
over the second around it. A pause falls to the hiss and no further. The level is the mean square about the block's
median, so a DC offset left in a hole still reads empty (a per-frame variance read the flat top of a 2 ms stretch of
bass as a hole: 150 false dropouts on realistic-v2's music). A mute longer than that second is found against the whole
window's quiet level instead: frames under `MUTE_DBFS` on a tape whose quiet level stands `DROPOUT_DEPTH_DB` over it.
The depth is the quiet level over the hole's level, in dB.
"""

import numpy as np
import scipy.ndimage

from modules import config as cfg
from modules.defect_impulses import make_event, true_runs
from modules.vhs_analysis import CLIP_MIN_PEAK

CLIP_MIN_RUN = 3
# A smooth crest inside `CLIP_FLAT` of the peak reads under 0.02 dB of depth (its edges are nearly flat too); a clipped
# run's edges are steep. On realistic-v2 a run at the peak of a hum fixture's bass crest read 0.0 dB.
CLIP_MIN_DEPTH_DB = 0.05
CLIP_FLAT = 0.002
# Invalidate maps that measured slopes on rectified samples across a polarity change.
CLIP_DEPTH_REVISION = 2
DROPOUT_FRAME_S = 0.001
# Three 1 ms frames: the shortest oxide dropout (5 ms with 0.5 ms edges) holds them, and the near-zero stretch of a
# loud bass wave never does (single 2 ms frames there read 21-23 dB down on realistic-v2's music). A shorter run that
# is already a digital mute (`MUTE_DBFS`) is kept separately: a 2 ms zeroed gap holds one floor frame.
DROPOUT_MIN_FRAMES = 3
DROPOUT_COARSE_S = 0.02
DROPOUT_CONTEXT_S = 1.0
DROPOUT_PERCENTILE = 10.0
DROPOUT_DEPTH_DB = 20.0
# Part of the map's settings digest. Earlier maps lost silent runs across blocks or misread anti-phase stereo.
DROPOUT_REVISION = 4
MUTE_DBFS = -90.0
LEVEL_FLOOR_DBFS = -120.0


def _clip_depth_db(samples, lo, hi):
    """How far past the plateau the clipped run `[lo, hi)` would have reached, in dB (the module docstring)."""
    level = float(np.mean(np.abs(samples[lo:hi])))
    edges = [abs(samples[lo] - samples[lo - 1]) if lo > 0 else 0.0]
    edges.append(abs(samples[hi - 1] - samples[hi]) if hi < len(samples) else 0.0)
    overshoot = max(edges) * (hi - lo) / 4.0
    return float(20.0 * np.log10((level + overshoot) / max(level, 1e-12)))


def plateau(samples, peaks):
    """Check a mapped run against its own crest as well as the channel extremes.

    A different repaired run can now exceed the original ceiling. An unchanged
    run still contains its own ceiling. Detection still uses whole-file peaks.
    """
    high, low = _plateaus(samples, peaks)
    local = (samples.max(initial=0), -samples.min(initial=0))
    local_high, local_low = _plateaus(samples, local)
    return high | low | local_high | local_low


def _plateaus(samples, peaks):
    top, bottom = peaks
    high = samples >= (1.0 - CLIP_FLAT) * top if top >= CLIP_MIN_PEAK else np.zeros(len(samples), dtype=bool)
    low = samples <= -(1.0 - CLIP_FLAT) * bottom if bottom >= CLIP_MIN_PEAK else np.zeros(len(samples), dtype=bool)
    return high, low


def clip_events(samples, peaks, offset, core, channel):
    """The clipped runs of one channel's buffer that start inside `core`; `peaks` are its whole-file `(max, -min)`."""
    data = np.asarray(samples, dtype=np.float64)
    events = []
    high, low = _plateaus(data, peaks)
    for lo, hi in sorted(true_runs(high) + true_runs(low)):
        depth = _clip_depth_db(data, lo, hi) if hi - lo >= CLIP_MIN_RUN and core[0] <= offset + lo < core[1] else 0.0
        if depth >= CLIP_MIN_DEPTH_DB:
            events.append(make_event("clip", offset + lo, offset + hi, channel, depth, {"samples": int(hi - lo)}))
    return events


def frame_levels_db(mono, frame):
    """Each whole frame's mean square in dB, never under `LEVEL_FLOOR_DBFS`."""
    count = len(mono) // frame
    frames = np.asarray(mono[slice(count * frame)], dtype=np.float64).reshape(count, frame)
    return np.maximum(10.0 * np.log10(np.mean(frames**2, axis=1) + 1e-30), LEVEL_FLOOR_DBFS)


def _local_floor(mono, rate, count, frame):
    """Per fine frame, the 10th percentile of the 20 ms levels over `DROPOUT_CONTEXT_S` around it."""
    coarse = max(frame, int(DROPOUT_COARSE_S * rate) // frame * frame)
    levels = frame_levels_db(mono, coarse)
    if not len(levels):
        return np.full(count, LEVEL_FLOOR_DBFS)
    size = max(3, int(DROPOUT_CONTEXT_S * rate / coarse))
    floor = scipy.ndimage.percentile_filter(levels, DROPOUT_PERCENTILE, size=size, mode="nearest")
    index = np.minimum(np.arange(count) * frame // coarse, len(floor) - 1)
    return floor[index]


def _tape_floor(levels):
    """The quiet level of the frames over `MUTE_DBFS`, or `LEVEL_FLOOR_DBFS` when the window holds none."""
    live = levels[levels > MUTE_DBFS]
    return float(np.percentile(live, DROPOUT_PERCENTILE)) if len(live) else LEVEL_FLOOR_DBFS


def _reference(mono, rate, frame, levels, muted=None):
    """Per frame, the level a hole is measured against, and the mask of holes."""
    local = _local_floor(mono, rate, len(levels), frame)
    tape = _tape_floor(levels)
    hole = (levels < local - DROPOUT_DEPTH_DB) & (local > MUTE_DBFS)
    mute = (levels < MUTE_DBFS) & (tape > MUTE_DBFS + DROPOUT_DEPTH_DB)
    if muted is not None:
        mute &= muted
    return np.where(hole, local, tape), hole | mute


def _aligned(mono, rate, offset):
    """The buffer from its first absolute multiple of the coarse frame, about its median, and that sample's offset.

    The samples skipped lie in the block's context, so a block reads its own core as the whole file does.
    """
    frame = max(1, int(DROPOUT_FRAME_S * rate))
    skip = (-offset) % max(frame, int(DROPOUT_COARSE_S * rate) // frame * frame)
    data = np.asarray(mono[skip:], dtype=np.float64)
    return data - (float(np.median(data)) if len(data) else 0.0), offset + skip


def _dropout(reference, levels, lo, hi, start, stop):
    """The dropout event over fine frames `[lo, hi)`, absolute samples `[start, stop)`."""
    floor = reference[lo:hi]
    depth = float(np.mean(floor - levels[lo:hi]))
    return make_event("dropout", start, stop, None, depth, {"floor_db": float(np.mean(floor))})


def _multichannel(audio):
    """Whether `audio` has more than one channel."""
    return audio is not None and np.ndim(audio) >= 2 and audio.shape[1] > 1


def _channels_muted(channel_audio, rate, offset, frame, levels):
    """Frame mask where every channel falls under `MUTE_DBFS`, or None when mono or no frame reads silent."""
    if not _multichannel(channel_audio):
        return None
    if not np.any(levels < MUTE_DBFS):
        return None
    masks = [
        frame_levels_db(_aligned(channel_audio[:, index], rate, offset)[0], frame) < MUTE_DBFS for index in range(channel_audio.shape[1])
    ]
    return np.logical_and.reduce(masks)


def _is_silent_window(silent_windows, levels, muted):
    """True when every frame of every channel sits below `MUTE_DBFS`."""
    return silent_windows is not None and bool(np.all(levels < MUTE_DBFS)) and (muted is None or bool(np.all(muted)))


def _channel_tail(channel, offset, stop, rate, limit):
    aligned, _ = _aligned(channel, rate, offset)
    return _run_in_hole(aligned[stop:], aligned[stop - 1], limit)


def _silent_tail(data, channel_audio, offset, stop, rate):
    """Trailing partial-frame mute samples at EOF across `data` and every channel of `channel_audio`."""
    limit = 10.0 ** (MUTE_DBFS / 20.0)
    tail = _run_in_hole(data[stop:], data[stop - 1], limit)
    if not tail or not _multichannel(channel_audio):
        return tail
    tails = [_channel_tail(channel_audio[:, index], offset, stop, rate, limit) for index in range(channel_audio.shape[1])]
    return min([tail] + tails)


def dropout_events(mono, rate, offset, core, silent_windows=None, channel_audio=None):
    """The dropouts and mutes of a mono buffer that overlap `core`, their depth in dB.

    Every statistic is the buffer's own, not the whole file's: the median the levels are taken about, the quiet level a
    mute is read against (`_tape_floor`) and the local floor are read over this window (its core and context), so the
    same samples can read differently in another window. A window entirely below the mute threshold has no reference.
    Record its bounds in `silent_windows` so the map can extend a confirmed mute through it in either direction; when
    `channel_audio` is supplied, every channel must read below the mute threshold so anti-phase stereo is not misread.
    """
    frame = max(1, int(DROPOUT_FRAME_S * rate))
    data, aligned_offset = _aligned(mono, rate, offset)
    levels = frame_levels_db(data, frame)
    if not len(levels):
        return []
    muted = _channels_muted(channel_audio, rate, offset, frame, levels)
    if _is_silent_window(silent_windows, levels, muted):
        stop = len(levels) * frame
        stop += _silent_tail(data, channel_audio, offset, stop, rate)
        silent_windows.append((aligned_offset, aligned_offset + stop))
        return []
    reference, holes = _reference(data, rate, frame, levels, muted)
    found = _holes(holes, aligned_offset, frame, core, levels if cfg.TWO_PASS_VERIFIED_REPAIR else None)
    return [_dropout(reference, levels, lo, hi, *_sample_edges(data, (lo, hi), frame, reference, aligned_offset)) for lo, hi in found]


def _sample_edges(data, frames, frame, reference, offset):
    """The hole's absolute `[start, stop)` refined to the sample: each end of the frame run `[lo, hi)` extended outward,
    at most `frame` samples, through the samples still in the hole (`_run_in_hole`). A run of whole frames leaves up to a
    frame of the hole at either end in a frame that also holds programme, and the repair then read those near-zero
    stubs as reliable context (on music a 20 ms hole repaired to 9.7 dB against 32.9 with its exact span)."""
    lo, hi = frames
    limit = 10.0 ** ((float(np.min(reference[lo:hi])) - DROPOUT_DEPTH_DB) / 20.0)
    start, stop = lo * frame, hi * frame
    start -= _run_in_hole(data[slice(max(0, start - frame), start)][::-1], data[start], limit)
    stop += _run_in_hole(data[slice(stop, stop + frame)], data[stop - 1], limit)
    return offset + start, offset + stop


def _run_in_hole(samples, edge, limit):
    """How many of `samples` (read outward from the hole's edge sample `edge`) stay in the hole: under `limit` about
    the median (empty) or within `limit` of `edge` (a held value)."""
    inside = (np.abs(samples) < limit) | (np.abs(samples - edge) < limit)
    outside = np.flatnonzero(~inside)
    return int(outside[0]) if outside.size else len(samples)


def _holes(mask, offset, frame, core, levels=None):
    """Runs touching the core, including a previous block's mute continuing past its right context.

    Ordinary holes need `DROPOUT_MIN_FRAMES` (3 ms). A shorter run that is already a digital mute
    (`MUTE_DBFS` or quieter) is kept too: a 2 ms zeroed gap holds only one 1 ms frame at the floor,
    while a bass trough that reads 21-23 dB down stays above the mute floor and is still refused.
    """
    return [
        (lo, hi)
        for lo, hi in true_runs(mask)
        if _hole_kept(lo, hi, levels) and offset + lo * frame < core[1] and offset + hi * frame > core[0]
    ]


def _hole_kept(lo, hi, levels):
    """Whether the hole run `[lo, hi)` is long enough, or a short digital mute."""
    length = hi - lo
    if length >= DROPOUT_MIN_FRAMES:
        return True
    if length < 1 or levels is None:
        return False
    return float(np.min(levels[lo:hi])) <= MUTE_DBFS
