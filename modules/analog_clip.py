"""The scan's clipping verdict for a clip made before an analog capture (`declip_verdict: analog`).

On VHS the VCR or the camcorder clipped, then the signal passed analog stages and a converter, so its plateau is no
longer digitally exact: the `count` verdict (20+ samples at |x| >= 0.985) misses a rail under full scale and the
`plateau` verdict (flat runs within 1e-6) reads clean once a low-pass, a 2 Hz high-pass, noise or a resample has
touched it. What survives is the amplitude histogram: a rail piles samples up at one level, while unclipped
programme thins out towards its peak.

Per channel polarity the search takes the samples at or over `FLOOR` of the polarity's peak, bins their log-amplitude
in `BIN` steps, and divides the mean count of `PILE_BINS` adjacent bins by the mean of the bins `REF_FAR` to
`REF_NEAR` bins under them (6-15 % lower), over every position with `MIN_PILE` or more samples. It fires when that
ratio reaches `RATIO`. Frames whose RMS stays within `STEADY` of a neighbour are left out first, with one frame on
each side, since a steady tone (a lineup tone at the head of a tape) piles at its own crest the same way.

Probe (2026-12-07, 12 s synthetic speech- and music-like programme, 5 seeds, rails at 0.6 and 0.9 with 0.05 % or
0.5 % of the samples over them, each through 10 chains of a 20 kHz low-pass, a 2 Hz high-pass, noise at -70 or -50
dBFS, a 44.1-48 kHz resample and a 16-bit quantiser): clipped 1.84-33.1, recall 398 of 400 at 2.0 (the two misses
mild music clips through a resample and noise); controls (peak-normalised, compressed, AAC-like 15 kHz overshoot, a
DC offset, a lookahead limiter, a 1 kHz tone at the peak ahead of the programme) 0-1.74, 0 of 960 fired. `plateau`
fired on 80 of 400 clipped cases (only the raw and quantised chains), `count` on 23.
"""

import numpy as np

FLOOR = 0.3
BIN = 0.005
PILE_BINS = 3
REF_FAR = 30
REF_NEAR = 12
MIN_PILE = 30
RATIO = 2.0
FRAME = 1024
STEADY = 0.02
# Fewer samples than this over a polarity's floor hold no histogram worth reading.
MIN_SAMPLES = 1000


def _frame_rms(values, frames):
    return np.sqrt(np.mean(values[: frames * FRAME].reshape(frames, FRAME) ** 2, axis=1)) + 1e-12


def unsteady(values):
    """The frames of `values` whose RMS moves by over `STEADY` (log) from both neighbours, as do their neighbours'."""
    values = np.asarray(values, dtype=np.float64)
    frames = len(values) // FRAME
    if frames < 3:
        return values
    moves = np.abs(np.diff(np.log(_frame_rms(values, frames)))) > STEADY
    keep = np.concatenate(([False], moves[1:] & moves[:-1], [False]))
    keep = keep & np.concatenate(([False], keep[:-1])) & np.concatenate((keep[1:], [False]))
    return values[: frames * FRAME].reshape(frames, FRAME)[keep].ravel()


def _histogram(folded):
    """Counts of the log-amplitude of the samples at or over `FLOOR` of the peak of `folded`, `BIN` wide."""
    logs = np.log(folded[folded >= FLOOR * folded.max()])
    counts, _edges = np.histogram(logs, np.arange(logs.min(), logs.max() + BIN, BIN))
    return counts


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


def polarity_ratio(folded):
    """The pile ratio of one sign-folded polarity (0 with fewer than `MIN_SAMPLES` positive samples)."""
    folded = folded[folded > 0]
    return _pile_ratio(_histogram(folded)) if len(folded) >= MIN_SAMPLES else 0.0


def channel_ratio(values):
    """The higher pile ratio of the two polarities of one channel, read on its unsteady frames."""
    values = unsteady(values)
    return max(polarity_ratio(values), polarity_ratio(-values))


def _channels(signal):
    values = np.array(signal, dtype=np.float64, ndmin=2)
    return values.T if values.shape[0] == 1 and values.shape[1] > 1 else values


def analog_clipped(signal, _rate=None):
    """True when any channel polarity of `signal` piles up at a rail by `RATIO` or more."""
    return any(channel_ratio(column) >= RATIO for column in _channels(signal).T)
