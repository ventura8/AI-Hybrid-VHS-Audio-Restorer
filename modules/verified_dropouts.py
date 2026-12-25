"""Which mapped dropouts are tape damage: a digital mute, or a level that falls and comes back at once.

The detector proposes every short dip under the local quiet level, and on speech most of them are the programme's own
gaps. Of the 14 local tapes' 212 dropouts all but 15 fade in or out over tens of milliseconds; a head clog, a crease or
a muted splice does not. A dropout counts here when the level stands `RISE_DB` over the hole within `EDGE_MS` on both
sides, or when its samples are held at digital silence between two live sides. The silence before a recording starts has
no live side before it, so it is never one.
"""

import numpy as np

from modules import defect_levels, verified_mutes

BLOCK_S = 0.002
EDGE_BLOCKS = 2
RISE_DB = 15.0
SHOULDER_S = defect_levels.DROPOUT_COARSE_S


PROVEN = "damaged"


def supported(event, audio, rate):
    """`damaged`, or an event whose damage the source already proved (`PROVEN` in its meta): the engine's own output
    fills a hole's edges and floor, so the finished tape no longer shows what the source did."""
    return bool((event.get("meta") or {}).get(PROVEN)) or damaged(event, audio, rate)


def damaged(event, audio, rate):
    """Whether the mapped dropout `event` (its samples in `audio`) is damage rather than a gap in the programme."""
    start, stop = int(event["start"]), int(event["end"])
    if not 0 < start < stop < len(audio) or stop - start > verified_mutes.max_samples(rate):
        return False
    low = max(0, start - max(1, round(SHOULDER_S * rate)))
    power = _power(audio[slice(low, stop + start - low)], event.get("channel"))
    return _abrupt(power, start - low, stop - low, rate) or _muted(power, start - low, stop - low, rate)


def _power(window, channel):
    """The mean square per sample of the event's own channel, of every channel when it names none."""
    window = np.asarray(window, dtype=np.float64)
    return np.mean((window if channel is None else window[:, [channel]]) ** 2, axis=1)


def _abrupt(power, start, stop, rate):
    """Whether both sides stand `RISE_DB` over the hole's median level within `EDGE_BLOCKS` blocks of its edges."""
    width = max(1, round(BLOCK_S * rate))
    hole = _levels(power[start:stop], width)
    limit = np.median(hole) + RISE_DB
    before = _levels(power[slice(max(0, start - EDGE_BLOCKS * width), start)][::-1], width)
    after = _levels(power[slice(stop, stop + EDGE_BLOCKS * width)], width)
    return bool(before.max() >= limit and after.max() >= limit)


def _levels(power, width):
    """The level (dB) of each whole block of `width`; of the whole run when it is shorter."""
    count = max(1, len(power) // width)
    blocks = power[: count * width].reshape(count, -1) if len(power) >= width else power[None]
    return 10 * np.log10(blocks.mean(axis=1) + 1e-14)


def _muted(power, start, stop, rate):
    """Whether the hole holds digital silence for a detector frame or more, between two sides that are not silent."""
    silent = np.concatenate(([0], np.cumsum(power[start:stop] == 0)))
    frame = max(1, round(defect_levels.DROPOUT_FRAME_S * rate))
    held = stop - start >= frame and bool(np.any(silent[frame:] - silent[:-frame] == frame))
    floor = 10 ** (defect_levels.MUTE_DBFS / 10)
    return held and power[:start].mean() > floor and power[stop:].mean() > floor
