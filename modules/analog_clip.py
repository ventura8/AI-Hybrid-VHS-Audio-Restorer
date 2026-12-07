"""The scan's clipping verdict for a clip made before an analog capture (`declip_verdict: analog`).

On VHS the VCR or the camcorder clipped, then the signal passed analog stages and a converter, so its plateau is no
longer digitally exact: the `count` verdict (20+ samples at |x| >= 0.985) misses a rail under full scale and the
`plateau` verdict (flat runs within 1e-6) reads clean once a low-pass, a 2 Hz high-pass, noise or a resample has
touched it. What survives is the amplitude histogram: a rail piles samples up at one level, while unclipped
programme thins out towards its peak.

Per channel polarity the search takes the samples at or over `FLOOR` of the polarity's peak, bins their log-amplitude
in `BIN` steps, and divides the mean count of `PILE_BINS` adjacent bins by the mean of the bins `REF_FAR` to
`REF_NEAR` bins under them (6-15 % lower), over every position with `MIN_PILE` or more samples. It fires when that
ratio reaches `RATIO`. Frames of `FRAME_S` (1024 samples at 48 kHz, scaled with the rate) whose RMS stays within
`STEADY` of a neighbour are left out first, with one frame on each side, since a steady tone (a lineup tone at the
head of a tape) piles at its own crest the same way.

A coarse quantiser (8-bit, mu-law, a quiet 16-bit capture) puts single levels in the log bins with empty bins between
them, which reads as a pile. The quantiser step (the median gap between the distinct levels over the floor) sets a
second floor where a bin holds at least `STEP_BINS` steps; the bins under it are dropped. A polarity those drops leave
with too few bins cannot be read: its ratio reads 0, and `analog_clipped` returns None unless another polarity fires,
so the scanner falls back to `count` (`clipping_verdict: count`) instead of reading no clip. 8-bit programme
hard-clipped at full scale is then found by `count`, and unclipped 8-bit, mu-law or quiet 16-bit stays clean, since
`count` needs samples at 0.985. A 16-bit source keeps its bins far lower: one clipped at a peak of 0.05 still fires.

Soft saturation (a tanh-like tape or preamp curve) is not a rail and mostly does not fire (tanh k=1.5 and k=3 never,
k=8 on 1 of 5 seeds); adeclip, which repairs flat tops, has nothing to repair there either.

The channel is read in blocks of `BLOCK_FRAMES` frames, four passes (frame RMS, peaks, the floor's lowest sample, histogram), so the extra
memory stays a few MB whatever the tape's length.

Probe (2026-12-07, 12 s synthetic speech- and music-like programme, 5 seeds, rails at 0.6 and 0.9 with 0.05 % or
0.5 % of the samples over them, each through 10 chains of a 20 kHz low-pass, a 2 Hz high-pass, noise at -70 or -50
dBFS, a 44.1-48 kHz resample and a 16-bit quantiser): see docs/configuration.md, "declip_verdict", for the table.
"""

import numpy as np

FLOOR = 0.3
BIN = 0.005
PILE_BINS = 3
REF_FAR = 30
REF_NEAR = 12
MIN_PILE = 30
RATIO = 2.0
FRAME_S = 1024 / 48000
DEFAULT_RATE = 48000
STEADY = 0.02
# Fewer samples than this over a polarity's floor hold no histogram worth reading.
MIN_SAMPLES = 1000
# A log bin at the floor spans at least this many quantiser steps.
STEP_BINS = 3
# Distinct levels read for the quantiser step: the first samples over the floor.
STEP_SAMPLES = 1 << 18
BLOCK_FRAMES = 256


def frame_length(rate=None):
    """The steady-frame length in samples at `rate` (1024 at 48 kHz)."""
    return max(1, int(round(FRAME_S * (rate or DEFAULT_RATE))))


def _frame_rms(values, frame, frames):
    rms = np.empty(frames)
    for first in range(0, frames, BLOCK_FRAMES):
        last = min(first + BLOCK_FRAMES, frames)
        span = slice(first * frame, last * frame)
        block = np.asarray(values[span], dtype=np.float64).reshape(-1, frame)
        rms[first:last] = np.sqrt(np.mean(block**2, axis=1))
    return rms + 1e-12


def kept_frames(values, frame):
    """The frames whose RMS moves by over `STEADY` (log) from both neighbours, as do their neighbours' (None: under 3)."""
    frames = len(values) // frame
    if frames < 3:
        return None
    moves = np.abs(np.diff(np.log(_frame_rms(values, frame, frames)))) > STEADY
    keep = np.concatenate(([False], moves[1:] & moves[:-1], [False]))
    return keep & np.concatenate(([False], keep[:-1])) & np.concatenate((keep[1:], [False]))


def _kept_blocks(values, frame, keep):
    """The kept samples of `values` as float64 blocks of at most `BLOCK_FRAMES` frames."""
    if keep is None:
        yield np.asarray(values, dtype=np.float64)
        return
    for first in range(0, len(keep), BLOCK_FRAMES):
        chosen = keep[slice(first, first + BLOCK_FRAMES)]
        if chosen.any():
            span = slice(first * frame, (first + len(chosen)) * frame)
            block = np.asarray(values[span], dtype=np.float64)
            yield block.reshape(-1, frame)[chosen].ravel()


def unsteady(values, rate=None):
    """The samples of the kept frames of `values` (all of them under 3 frames)."""
    values = np.asarray(values)
    frame = frame_length(rate)
    blocks = list(_kept_blocks(values, frame, kept_frames(values, frame)))
    return np.concatenate(blocks) if blocks else np.zeros(0)


def _peaks(blocks):
    """Per polarity (positive, negative): the peak and the count of samples over 0."""
    peaks, counts = np.zeros(2), np.zeros(2, dtype=np.int64)
    for block in blocks():
        for side, folded in enumerate((block, -block)):
            positive = folded[folded > 0]
            counts[side] += len(positive)
            peaks[side] = max(peaks[side], positive.max(initial=0.0))
    return peaks, counts


def quantiser_step(levels):
    """The median gap between the distinct values of `levels` (0 with fewer than two)."""
    distinct = np.unique(levels)
    return float(np.median(np.diff(distinct))) if len(distinct) > 1 else 0.0


def _lowest_over(blocks, sign, level):
    """The lowest sample of the polarity `sign` at or over `level`."""
    lowest = np.inf
    for block in blocks():
        folded = sign * block
        lowest = min(lowest, folded[folded >= level].min(initial=np.inf))
    return lowest


def _log_histogram(blocks, sign, peak):
    """`BIN`-wide counts of the log-amplitude of the samples at or over `FLOOR` of `peak`, from the lowest of them up,
    the first of those samples, and the lowest."""
    lowest = _lowest_over(blocks, sign, FLOOR * peak)
    low = np.log(lowest)
    bins = int((np.log(peak) - low) / BIN) + 1
    counts, sample, held = np.zeros(bins, dtype=np.int64), [np.zeros(0)], 0
    for block in blocks():
        folded = sign * block
        over = folded[folded >= FLOOR * peak]
        index = np.minimum(((np.log(over) - low) / BIN).astype(np.int64), bins - 1)
        counts += np.bincount(index, minlength=bins)
        sample.append(over[: max(STEP_SAMPLES - held, 0)])
        held += len(sample[-1])
    return counts, np.concatenate(sample), lowest


def _resolved(counts, sample, lowest):
    """`counts` (binned from `lowest` up) without the bins under the level where a bin spans `STEP_BINS` steps."""
    level = STEP_BINS * quantiser_step(sample) / BIN
    if level <= lowest:
        return counts
    dropped = int(np.ceil(np.log(level / lowest) / BIN))
    return counts[dropped:]


def _pile_ratio(counts):
    """The highest ratio of a `PILE_BINS` pile of `MIN_PILE` or more samples to the bins 6-15 % under it."""
    if len(counts) <= REF_FAR:
        return 0.0
    pile = np.convolve(counts, np.ones(PILE_BINS), "same")
    width = REF_FAR - REF_NEAR
    below = np.convolve(counts, np.ones(width) / width, "full")[: len(counts)]
    below = np.concatenate((np.zeros(REF_NEAR), below))[: len(counts)]
    usable = (pile >= MIN_PILE) & (np.arange(len(counts)) >= REF_FAR)
    if not usable.any():
        return 0.0
    return float(np.max(pile[usable] / PILE_BINS / (below[usable] + 1.0)))


def _side_read(blocks, sign, peak, count):
    """The polarity's pile ratio, or None when the quantiser's floor left it too few bins to read."""
    if count < MIN_SAMPLES:
        return 0.0
    counts, sample, lowest = _log_histogram(blocks, sign, peak)
    resolved = _resolved(counts, sample, lowest)
    if len(resolved) <= REF_FAR < len(counts):
        return None
    return _pile_ratio(resolved)


def _side_ratio(blocks, sign, peak, count):
    read = _side_read(blocks, sign, peak, count)
    return 0.0 if read is None else read


def _blocks_reads(blocks):
    peaks, counts = _peaks(blocks)
    return [_side_read(blocks, sign, peak, count) for sign, peak, count in zip((1.0, -1.0), peaks, counts)]


def _blocks_ratio(blocks):
    return max(0.0 if read is None else read for read in _blocks_reads(blocks))


def polarity_ratio(folded):
    """The pile ratio of one sign-folded polarity (0 with fewer than `MIN_SAMPLES` positive samples)."""
    folded = np.asarray(folded, dtype=np.float64)
    peaks, counts = _peaks(lambda: [folded])
    return _side_ratio(lambda: [folded], 1.0, peaks[0], counts[0])


def _channel_blocks(values, rate):
    frame = frame_length(rate)
    keep = kept_frames(values, frame)
    return lambda: _kept_blocks(values, frame, keep)


def channel_ratio(values, rate=None):
    """The higher pile ratio of the two polarities of one channel, read on its unsteady frames (0 where unreadable)."""
    return _blocks_ratio(_channel_blocks(values, rate))


def channel_reads(values, rate=None):
    """Both polarities' pile ratios of one channel, None for a polarity the quantiser left unreadable."""
    return _blocks_reads(_channel_blocks(values, rate))


def _channels(signal):
    values = np.asarray(signal)
    if values.ndim == 1:
        return values[:, None]
    return values.T if values.shape[0] == 1 and values.shape[1] > 1 else values


def _verdict(reads):
    """True when a read polarity reaches `RATIO`, else None when one could not be read, else False."""
    if max((read for read in reads if read is not None), default=0.0) >= RATIO:
        return True
    return None if None in reads else False


def analog_clipped(signal, rate=None):
    """True when any channel polarity of `signal` (at `rate`, 48 kHz if None) piles up at a rail by `RATIO` or more;
    otherwise None when a polarity was too coarsely quantised to read (the scanner then falls back to `count`), else
    False."""
    return _verdict([read for column in _channels(signal).T for read in channel_reads(column, rate)])
