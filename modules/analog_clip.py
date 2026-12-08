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

Review fix 2 (2026-12-07): each channel's DC is taken off first (a DC offset moved one polarity's rail away from the
other's), a pile counts only where two or more kept frames peak in it (or up to `OVERSHOOT_BINS` over it) with a
log-RMS spread of `HELD_SPREAD` or more (a held tone's crest, or the inner crest of a rich held waveform, is not a
rail: organ notes read 20.0 and now 1.54, a low-passed square 27.1 and now 1.76, held sine notes 5.5 and now 0), a
polarity with fewer than `MIN_SAMPLES` samples or a channel with too few kept frames is unreadable (None) where it
read 0, and a spectrum with a lossy coder's low-pass (`coded_cliff_db`) gives None unless a polarity fires, since a
coder smears the pile into the programme's own shape (an MP3 of a clip read 0.82). A constant channel reads 0.

Review fix 3 (2026-12-07): the DC taken off is the slow DC (`slow_dc`, the frame means over `DC_WINDOW_S`), not one
mean per channel: a 0.2 Hz drift at 8 % of the rail read 1.51 / 1.35 and now 5.57 / 4.91. A still DC stays one mean,
so a quantiser's grid holds. A cliff at `CODER_TOP_HZ` or over counts as a coder's only where the band over it is
emptied (`CODED_SILENCE_DB`): a 20 kHz brickwall on a 48 kHz capture read None and now False, while MP3 at 64-320
kbit/s (LAME's cut read at 20.3-20.9 kHz at 44.1 and 48 kHz from 96 kbit/s up, 17 kHz at 64) still falls back.

The channel is read in blocks of `BLOCK_FRAMES` frames, six passes (frame means, frame RMS, peaks with the frames' own peaks,
the floor's lowest sample, histogram) and up to `CLIFF_SEGMENTS` short segments for the spectrum, so the extra memory
stays a few MB whatever the tape's length.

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
# A best polarity from `DOUBT` up to `RATIO` is neither a rail nor clean: the verdict is None, so `count` decides. The
# synthetic controls top out at 1.57 (0 of 500 in the band) and the clips the study misses read 1.0-1.81; a clip behind
# a 20 kHz brickwall read 1.59 / 1.89, and 1.89 now falls back where it read False.
DOUBT = 1.65
FRAME_S = 1024 / 48000
DEFAULT_RATE = 48000
STEADY = 0.02
# Fewer samples than this over a polarity's floor hold no histogram worth reading: the polarity is unreadable.
MIN_SAMPLES = 1000
# A log bin at the floor spans at least this many quantiser steps.
STEP_BINS = 3
# Distinct levels read for the quantiser step: the first samples over the floor.
STEP_SAMPLES = 1 << 18
BLOCK_FRAMES = 256
# Samples per block of the DC pass.
DC_BLOCK = 1 << 20
# The slow DC is the mean of the frame means over about `DC_WINDOW_S`, linear between frame centres: a drift (a
# capture's coupling settling, a 0.2 Hz wander) moves the rail with it, which one mean per channel cannot follow.
DC_WINDOW_S = 0.5
DC_FRAMES = int(round(DC_WINDOW_S / FRAME_S)) | 1
# A slow DC that moves by under `DC_MOVE` of the channel's peak is one mean: a quantiser's levels then stay on its
# grid, which a sample-by-sample offset would scatter into a step too fine to read.
DC_MOVE = 0.01
# A rail is the peak of the frames that reach it: a pile counts only where `MIN_PILE_FRAMES` or more kept frames peak
# from one bin under it to `OVERSHOOT_BINS` over it (a low-passed rail rings over its level) and their log-RMS spreads
# by `HELD_SPREAD` or more. A held tone piles at its crest with every frame of the note at one RMS, and the crest of a
# rich held waveform (an organ) is not the frames' peak at all; louder and softer frames alike reach a rail.
MIN_PILE_FRAMES = 2
# Review fix 5: a frame whose samples stay within this share of the channel's peak of their own mean holds a DC level,
# not programme: five holds at +0.5 entered and left by 100-sample ramps read 2.47 on the side the slow DC mirrored.
STILL = 0.01
OVERSHOOT_BINS = 10
HELD_SPREAD = 0.02
# A lossy coder's low-pass: the long-term spectrum falls by `CODED_CLIFF_DB` or more from the band 0.5-1.5 kHz under a
# frequency to the band 0.2-1.2 kHz over it, somewhere from `CLIFF_LOW_HZ` to `CLIFF_EDGE_HZ` under Nyquist. A cliff
# read at `CODER_TOP_HZ` or over is a coder's only where it falls `CODED_SILENCE_DB` or more: a coder empties the band
# over its cut, while a converter's or a resampler's brickwall (at 20 kHz on 48 kHz, 22 kHz after an upsample) keeps
# the capture's own noise over it (a 20 kHz brickwall under -90 dBFS of noise read 48.7 dB at 19.5 kHz, MP3 at 48 kHz
# 74-78 dB at 20.5-20.9 kHz).
CODED_CLIFF_DB = 40.0
CODER_TOP_HZ = 19000.0
CODED_SILENCE_DB = 71.0
CLIFF_LOW_HZ = 8000.0
CLIFF_EDGE_HZ = 1300.0
# Under `CODER_TOP_HZ` the search runs on to `CLIFF_NEAR_EDGE_HZ` under Nyquist: LAME at 32 kHz cuts at 15.3 kHz, 0.7
# kHz under it, which a search to 1.3 kHz under it never reached (MP3 at 96-320 kbit/s read 25-30 dB at 14.6 kHz, not
# coded; to 0.9 kHz 61-66 dB at 15 kHz). A downsample to 22.05 or 32 kHz then reads 3-27.5 dB (soxr the highest).
# Over `CODER_TOP_HZ` the edge stays at `CLIFF_EDGE_HZ`: a noiseless 20 kHz Butterworth at 48 kHz falls 83 dB at 23 kHz.
CLIFF_NEAR_EDGE_HZ = 900.0
CLIFF_STEP_HZ = 100.0
CLIFF_SEGMENT = 2048
CLIFF_SEGMENTS = 128


def frame_length(rate=None):
    """The steady-frame length in samples at `rate` (1024 at 48 kHz)."""
    return max(1, int(round(FRAME_S * (rate or DEFAULT_RATE))))


def dc_offset(values):
    """The mean of `values` (non-finite samples left out), read in blocks (0 when empty)."""
    total = 0.0
    for first in range(0, len(values), DC_BLOCK):
        total += float(np.nansum(np.asarray(values[slice(first, first + DC_BLOCK)], dtype=np.float64)))
    return total / len(values) if len(values) else 0.0


def constant(values):
    """True when every sample of `values` equals the first (digital silence or a held DC level), read in blocks."""
    for first in range(0, len(values), DC_BLOCK):
        if np.any(np.asarray(values[slice(first, first + DC_BLOCK)]) != values[0]):
            return False
    return True


def _frame_rows(values, frame, first, last):
    return np.asarray(values[slice(first * frame, last * frame)], dtype=np.float64).reshape(-1, frame)


def _frame_means(values, frame, frames):
    """Per frame, the mean of `values`, and the channel's peak (non-finite samples left out)."""
    means, peak = np.empty(frames), 0.0
    for first in range(0, frames, BLOCK_FRAMES):
        last = min(first + BLOCK_FRAMES, frames)
        rows = _frame_rows(values, frame, first, last)
        means[first:last] = np.nansum(rows, axis=1) / frame
        peak = max(peak, float(np.nanmax(np.abs(rows), initial=0.0)))
    return means, peak


def _moving_sum(values):
    """The sum of `values` over the `DC_FRAMES` centred on each (fewer at the ends), as long as `values`."""
    first = DC_FRAMES // 2
    return np.convolve(values, np.ones(DC_FRAMES), "full")[first:][: len(values)]


def slow_dc(values, frame):
    """Per frame of `values`, the slow DC: the mean of the frame means over `DC_FRAMES` frames, or the channel's mean
    where that moves by under `DC_MOVE` of its peak (None under 3 frames)."""
    frames = len(values) // frame
    if frames < 3:
        return None
    means, peak = _frame_means(values, frame, frames)
    dc = _moving_sum(means) / _moving_sum(np.ones(frames))
    return dc if np.ptp(dc) >= DC_MOVE * peak else np.full(frames, dc_offset(values))


def dc_rows(dc, frame, first, last):
    """The slow DC of frames `first` to `last` per sample, `(frames, frame)`, linear between the frame centres."""
    lo, hi = max(first - 1, 0), min(last + 1, len(dc))
    centres = (np.arange(lo, hi) + 0.5) * frame - 0.5
    return np.interp(np.arange(first * frame, last * frame), centres, dc[lo:hi]).reshape(-1, frame)


def _frame_rms(values, frame, dc):
    rms = np.empty(len(dc))
    for first in range(0, len(dc), BLOCK_FRAMES):
        last = min(first + BLOCK_FRAMES, len(dc))
        block = _frame_rows(values, frame, first, last) - dc_rows(dc, frame, first, last)
        rms[first:last] = np.sqrt(np.mean(block**2, axis=1))
    return rms + 1e-12


def kept_frames(values, frame, dc):
    """The frames whose RMS (less the slow DC `dc`) moves by over `STEADY` (log) from both neighbours, as do their
    neighbours' (None when `dc` is None: under 3 frames)."""
    if dc is None:
        return None
    moves = np.abs(np.diff(np.log(_frame_rms(values, frame, dc)))) > STEADY
    keep = np.concatenate(([False], moves[1:] & moves[:-1], [False]))
    keep &= np.concatenate(([False], keep[:-1])) & np.concatenate((keep[1:], [False]))
    return keep & ~still_frames(values, frame, len(dc))


def _frame_spreads(values, frame, frames):
    """Per frame, the standard deviation of `values` about the frame's own mean, and the channel's peak."""
    spreads, peak = np.empty(frames), 0.0
    for first in range(0, frames, BLOCK_FRAMES):
        last = min(first + BLOCK_FRAMES, frames)
        rows = _frame_rows(values, frame, first, last)
        spreads[first:last] = np.nanstd(rows, axis=1)
        peak = max(peak, float(np.nanmax(np.abs(rows), initial=0.0)))
    return spreads, peak


def still_frames(values, frame, frames):
    """The frames whose samples move about their own mean by under `STILL` of the channel's peak: a held DC level (a
    mute pedestal, a fade held at one level), which the slow DC turns into a pile of its own."""
    spreads, peak = _frame_spreads(values, frame, frames)
    return spreads < STILL * peak


def _kept_blocks(values, frame, keep, dc):
    """The kept frames of `values` less the slow DC `dc` as float64 `(frames, frame)` blocks of at most `BLOCK_FRAMES`
    frames, or all of `values` less their mean as one 1-D block when `keep` is None."""
    if keep is None:
        yield np.asarray(values, dtype=np.float64) - dc_offset(values)
        return
    for first in range(0, len(keep), BLOCK_FRAMES):
        last = min(first + BLOCK_FRAMES, len(keep))
        chosen = keep[first:last]
        if chosen.any():
            yield (_frame_rows(values, frame, first, last) - dc_rows(dc, frame, first, last))[chosen]


def unsteady(values, rate=None):
    """The samples of the kept frames of `values`, the slow DC removed (all of them, less their mean, under 3 frames)."""
    values = np.asarray(values)
    frame = frame_length(rate)
    dc = slow_dc(values, frame)
    blocks = [block.ravel() for block in _kept_blocks(values, frame, kept_frames(values, frame, dc), dc)]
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


def _block_stats(block):
    return block.max(axis=1), -block.min(axis=1), np.log(np.sqrt(np.mean(block**2, axis=1)) + 1e-12)


def _frame_stats(blocks):
    """Per kept frame: its positive peak, its sign-folded negative peak and its log-RMS (None without frames)."""
    stats = [_block_stats(block) for block in blocks() if block.ndim == 2]
    return tuple(np.concatenate(column) for column in zip(*stats)) if stats else None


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


def _dropped_bins(sample, lowest):
    """The bins under the level where a bin spans `STEP_BINS` quantiser steps (0 where the floor sits over it)."""
    level = STEP_BINS * quantiser_step(sample) / BIN
    return int(np.ceil(np.log(level / lowest) / BIN)) if level > lowest else 0


def _resolved(counts, sample, lowest):
    """`counts` (binned from `lowest` up) without the bins under the level where a bin spans `STEP_BINS` steps."""
    dropped = _dropped_bins(sample, lowest)
    return counts[dropped:]


def _pile_ratios(counts):
    """Per bin, the ratio of the `PILE_BINS` pile centred there to the mean of the bins 6-15 % under it (0 where the
    pile holds under `MIN_PILE` samples or sits within `REF_FAR` bins of the floor)."""
    pile = np.convolve(counts, np.ones(PILE_BINS), "same")
    width = REF_FAR - REF_NEAR
    below = np.convolve(counts, np.ones(width) / width, "full")[: len(counts)]
    below = np.concatenate((np.zeros(REF_NEAR), below))[: len(counts)]
    usable = (pile >= MIN_PILE) & (np.arange(len(counts)) >= REF_FAR)
    return np.where(usable, pile / PILE_BINS / (below + 1.0), 0.0)


def _pile_ratio(counts, rails=None):
    """The highest ratio of a `PILE_BINS` pile of `MIN_PILE` or more samples to the bins 6-15 % under it, over the
    positions `rails` allows (all of them when None)."""
    if len(counts) <= REF_FAR:
        return 0.0
    ratios = _pile_ratios(counts)
    return float(np.max(ratios if rails is None else ratios * rails))


def rail_positions(frame_peaks, log_rms, low, positions):
    """Per pile position (a log bin counted from `low`): True where `MIN_PILE_FRAMES` or more frames peak from one bin
    under it to `OVERSHOOT_BINS` over it and their log-RMS spreads by `HELD_SPREAD` or more (a rail, not a crest)."""
    reached = frame_peaks > 0
    bins = np.floor((np.log(frame_peaks[reached]) - low) / BIN)
    order = np.argsort(bins)
    bins, values = bins[order], log_rms[reached][order]
    first = np.concatenate(([0.0], np.cumsum(values)))
    second = np.concatenate(([0.0], np.cumsum(values**2)))
    lo = np.searchsorted(bins, positions - 1, "left")
    hi = np.searchsorted(bins, positions + 1 + OVERSHOOT_BINS, "right")
    held = np.maximum(hi - lo, 1)
    mean = (first[hi] - first[lo]) / held
    spread = (second[hi] - second[lo]) / held - mean**2
    return (hi - lo >= MIN_PILE_FRAMES) & (spread >= HELD_SPREAD**2)


def _unreadable(count, frames):
    """True when a polarity with `count` samples over 0 holds too few to read, or its channel too few frames."""
    return count < MIN_SAMPLES or frames is None


def _too_coarse(counts, resolved):
    """True when the quantiser's floor left too few bins, or too few samples over the floor remain."""
    return len(resolved) <= REF_FAR < len(counts) or resolved.sum() < MIN_SAMPLES


def _side_read(blocks, sign, peak, count, frames):
    """The polarity's pile ratio over the positions where a rail can sit, or None (unreadable) with too few samples or
    frames, or where the quantiser's floor left too few bins."""
    if _unreadable(count, frames):
        return None
    counts, sample, lowest = _log_histogram(blocks, sign, peak)
    dropped = _dropped_bins(sample, lowest)
    resolved = counts[dropped:]
    if _too_coarse(counts, resolved):
        return None
    peaks = frames[0] if sign > 0 else frames[1]
    rails = rail_positions(peaks, frames[2], np.log(lowest), np.arange(len(resolved)) + dropped)
    return _pile_ratio(resolved, rails)


def _blocks_reads(blocks):
    peaks, counts = _peaks(blocks)
    frames = _frame_stats(blocks)
    return [_side_read(blocks, sign, peak, count, frames) for sign, peak, count in zip((1.0, -1.0), peaks, counts)]


def polarity_ratio(folded):
    """The pile ratio of one sign-folded polarity, with no frame guard (0 with fewer than `MIN_SAMPLES` positive
    samples)."""
    folded = np.asarray(folded, dtype=np.float64)
    peaks, counts = _peaks(lambda: [folded])
    if counts[0] < MIN_SAMPLES:
        return 0.0
    counts, sample, lowest = _log_histogram(lambda: [folded], 1.0, peaks[0])
    return _pile_ratio(_resolved(counts, sample, lowest))


def _channel_blocks(values, rate):
    frame = frame_length(rate)
    dc = slow_dc(values, frame)
    keep = kept_frames(values, frame, dc)
    return lambda: _kept_blocks(values, frame, keep, dc)


def channel_ratio(values, rate=None):
    """The higher pile ratio of the two polarities of one channel, read on its unsteady frames (0 where unreadable)."""
    return max(0.0 if read is None else read for read in channel_reads(values, rate))


def channel_reads(values, rate=None):
    """Both polarities' pile ratios of one channel, None for a polarity that cannot be read (0 on a constant channel)."""
    if constant(values):
        return [0.0, 0.0]
    return _blocks_reads(_channel_blocks(values, rate))


def _segment_starts(length):
    """Up to `CLIFF_SEGMENTS` evenly spaced starts of `CLIFF_SEGMENT`-sample segments in `length` samples."""
    if length < CLIFF_SEGMENT:
        return np.zeros(0, dtype=np.int64)
    return np.unique(np.linspace(0, length - CLIFF_SEGMENT, CLIFF_SEGMENTS).astype(np.int64))


def _spectrum_db(values, starts):
    window = np.hanning(CLIFF_SEGMENT)
    power = np.zeros(CLIFF_SEGMENT // 2 + 1)
    for start in starts:
        segment = np.asarray(values[slice(start, start + CLIFF_SEGMENT)], dtype=np.float64)
        power += np.abs(np.fft.rfft((segment - segment.mean()) * window)) ** 2
    return 10 * np.log10(power / len(starts) + 1e-30)


def _drop_at(spectrum, freqs, centre):
    under = spectrum[(freqs >= centre - 1500) & (freqs < centre - 500)]
    over = spectrum[(freqs > centre + 200) & (freqs <= centre + 1200)]
    return float(np.median(under) - np.median(over))


def cliff(values, rate=None):
    """The steepest fall of the long-term spectrum of `values` (at `rate`) from `CLIFF_LOW_HZ` to `CLIFF_EDGE_HZ` under
    Nyquist (`CLIFF_NEAR_EDGE_HZ` under it where that stays under `CODER_TOP_HZ`), in dB from the band 0.5-1.5 kHz
    under a frequency to 0.2-1.2 kHz over it, and that frequency ((0, 0) when
    too short or too slow)."""
    rate = rate or DEFAULT_RATE
    starts = _segment_starts(len(values))
    top = max(rate / 2 - CLIFF_EDGE_HZ, min(rate / 2 - CLIFF_NEAR_EDGE_HZ, CODER_TOP_HZ))
    centres = np.arange(CLIFF_LOW_HZ, top, CLIFF_STEP_HZ)
    if not len(starts) or not len(centres):
        return 0.0, 0.0
    spectrum = _spectrum_db(values, starts)
    freqs = np.fft.rfftfreq(CLIFF_SEGMENT, 1.0 / rate)
    drops = [_drop_at(spectrum, freqs, centre) for centre in centres]
    steepest = int(np.argmax(drops))
    return drops[steepest], float(centres[steepest])


def coded_cliff_db(values, rate=None):
    """The fall of `cliff` in dB."""
    return cliff(values, rate)[0]


def coder_lowpass(values, rate=None):
    """True when the spectrum of `values` shows a lossy coder's low-pass: a cliff of `CODED_CLIFF_DB` under
    `CODER_TOP_HZ`, or of `CODED_SILENCE_DB` (an emptied band) at any frequency."""
    drop, centre = cliff(values, rate)
    return drop >= CODED_SILENCE_DB or (drop >= CODED_CLIFF_DB and centre < CODER_TOP_HZ)


def _channels(signal):
    values = np.asarray(signal)
    if values.ndim == 1:
        return values[:, None]
    return values.T if values.shape[0] == 1 and values.shape[1] > 1 else values


def _fires(reads):
    """True when a read polarity (None: unreadable) reaches `RATIO`."""
    return max((read for read in reads if read is not None), default=0.0) >= RATIO


def _in_doubt(reads):
    """True when the best read polarity (None: unreadable) falls from `DOUBT` up to `RATIO`."""
    return DOUBT <= max((read for read in reads if read is not None), default=0.0) < RATIO


def _verdict(reads, coded=False):
    """True when a read polarity reaches `RATIO`, else None when one could not be read, the best one falls in the doubt
    band (`DOUBT` up to `RATIO`) or the source was lossy coded, else False."""
    if _fires(reads):
        return True
    return None if coded or None in reads or _in_doubt(reads) else False


def analog_clipped(signal, rate=None):
    """True when any channel polarity of `signal` (at `rate`, 48 kHz if None) piles up at a rail by `RATIO` or more;
    otherwise None when a polarity could not be read, the best one reads from `DOUBT` up to `RATIO`, or a channel's
    spectrum shows a lossy coder's low-pass (the scanner then falls back to `count`), else False."""
    columns = _channels(signal).T
    reads = [read for column in columns for read in channel_reads(column, rate)]
    return _verdict(reads, any(coder_lowpass(column, rate) for column in columns))
