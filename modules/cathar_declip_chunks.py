"""Where cathar's SPADE declip may cut a file in time so that the chunks declip to the whole file's samples.

`cathar declip --method spade --threshold T` compares every sample with the absolute threshold T (0.95), so a
chunk needs nothing read from the whole file. Its Gabor frame grid is anchored at the file's first sample: a
chunk that starts at a sample index that is not a multiple of 256 shifts the grid and changes clipped samples
seconds after the cut. Measured on cathar 0.8.0 (2026-12-02): a cut at a multiple of 256 samples from the
file's start with no sample at or above T within 1 s of it gives the whole file's samples back; a cut 0.01 s
from clipping changed 12 samples.

`plan_cuts` places one cut near each multiple of the target chunk length: the nearest multiple of `GRID`
whose `GUARD_S` neighbourhood, in every channel, holds no sample at or above the threshold. Where no such
multiple lies within `SEARCH_S` of the target, the file is not cut there. A cut also stays `GUARD_S` from
either end of the file, so no chunk is shorter than that. A file clipped everywhere has no cut and declips
whole.

The threshold is read in float32, as cathar reads it, one step under: a sample at float32(0.95) is below
the float64 0.95 but at cathar's threshold, and a cut must keep clear of it too.
"""

import numpy as np

# SPADE's frame hop in samples: a chunk must start on this grid, counted from the file's first sample.
GRID = 256
# No sample at or above the threshold within this many seconds of a cut.
GUARD_S = 1.0
# How far from its target a cut may move, in seconds.
SEARCH_S = 60.0


def clipped_indices(audio, threshold):
    """The sorted sample indices where any channel of `audio` (frames x channels) reaches `threshold`."""
    level = np.nextafter(np.float32(threshold), np.float32(0.0))
    hits = [np.flatnonzero(np.abs(audio[:, channel]) >= level) for channel in range(audio.shape[1])]
    return np.unique(np.concatenate(hits)) if hits else np.zeros(0, dtype=np.int64)


def _candidates(target, total, search, guard):
    """The multiples of `GRID` within `search` samples of `target`, at least `guard` samples (and one `GRID`)
    inside either end of the file."""
    margin = max(GRID, guard)
    low = max(margin, -(-(target - search) // GRID) * GRID)
    high = min(total - margin, target + search)
    return np.arange(low, high + 1, GRID, dtype=np.int64)


def safe_cut(clips, target, total, guard, search):
    """The multiple of `GRID` nearest `target` with no index of `clips` within `guard` samples, or None."""
    candidates = _candidates(target, total, search, guard)
    left = np.searchsorted(clips, candidates - guard, side="left")
    right = np.searchsorted(clips, candidates + guard, side="right")
    safe = candidates[left == right]
    if safe.size == 0:
        return None
    return int(safe[np.argmin(np.abs(safe - target))])


def plan_cuts(audio, rate, threshold, chunk_s):
    """The cut sample indices, ascending, for chunks of about `chunk_s` seconds; none when `chunk_s` <= 0."""
    return plan_cuts_from(clipped_indices(audio, threshold), audio.shape[0], rate, chunk_s)


def _cuts(clips, total, step, rate):
    """A safe cut near every multiple of `step`, where one exists."""
    guard, search = int(round(GUARD_S * rate)), min(int(round(SEARCH_S * rate)), step // 2)
    cuts = (safe_cut(clips, target, total, guard, search) for target in range(step, total, step))
    return sorted({cut for cut in cuts if cut is not None})


def bounds(cuts, total):
    """The (start, end) sample span of each chunk between the cuts."""
    edges = [0] + list(cuts) + [total]
    return list(zip(edges[:-1], edges[1:]))


def _keep_edges(edges, hits, guard):
    """Retain the first and last hit per guard interval, including intervals split over multiple reads.

    Their guard regions overlap and cover every interior hit's region, both for safe cuts and for the
    confined runner's outward grid rounding. The splice still tests each original sample.
    """
    if not hits.size:
        return
    breaks = np.flatnonzero(np.diff(hits // guard)) + 1
    for group in np.split(hits, breaks):
        key = group[0] // guard
        first = edges.get(key, (group[0],))[0]
        edges[key] = (first, group[-1])


def scan_clips(input_wav, threshold, block):
    """Return (guard endpoints, frames, rate) for both declip planners, retaining at most two hits per second."""
    import soundfile as sf

    edges, offset = {}, 0
    with sf.SoundFile(str(input_wav)) as reader:
        rate = reader.samplerate
        guard = max(1, int(round(GUARD_S * rate)))
        for chunk in reader.blocks(blocksize=block, dtype="float32", always_2d=True):
            _keep_edges(edges, clipped_indices(chunk, threshold) + offset, guard)
            offset += chunk.shape[0]
    clips = np.asarray(list(edges.values()), dtype=np.int64)
    return np.unique(clips), offset, rate


def plan_cuts_from(clips, total, rate, chunk_s):
    """`plan_cuts` on already scanned clip indices of a file of `total` frames."""
    step = int(round(chunk_s * rate))
    if step <= 0 or total <= step:
        return []
    return _cuts(clips, total, step, rate)
