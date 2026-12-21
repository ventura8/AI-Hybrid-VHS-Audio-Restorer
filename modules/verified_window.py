"""Bounded windows for verified repair: each event's span plus the context its methods and readings need.

A 35 min tape cannot copy itself once per event. The window holds the mapped span, the fade and
surround the guard reads, the AR / NMR context of the click and crackle readings, the dropout
neighbourhood, Burg's 4096-sample fit, and the similarity copy's 4 s search. Attempts run on that
window; only the changed span is written back.
"""

import numpy as np

from modules import defect_levels, event_repair, gap_similarity, verified_guard
from modules.defect_audibility import HALF_WINDOW
from modules.defect_impulses import AR_FRAME
from modules.defect_levels import DROPOUT_CONTEXT_S
from modules.ear import defect_clip

WIDEN_MAX = 64
SCORE_PAD = 2048


def bounds(event, rate, length):
    """`(low, high)` of the window `event` needs on an array of `length` samples."""
    start, stop = int(event["start"]), int(event["end"])
    margin = _margin(event, start, stop, rate)
    return _aligned(max(0, start - margin), min(length, stop + margin), length)


def extract(audio, window):
    """A writable copy of `audio[low:high]`."""
    low, high = window
    return np.array(audio[low:high], dtype=np.float32, copy=True)


def remap(event, low):
    """`event` with sample indices relative to a window that starts at `low`."""
    return {**event, "start": int(event["start"]) - low, "end": int(event["end"]) - low}


def write_back(audio, window, repaired, span):
    """Copy `repaired`'s `span` (window coordinates) into `audio`."""
    low, _high = window
    start, stop = span
    audio[slice(low + start, low + stop)] = repaired[start:stop]


def write_changed(audio, window, repaired):
    """Copy every sample of `repaired` that differs from `audio` on `window`."""
    low, high = window
    current = audio[low:high]
    changed = np.any(repaired != current, axis=1)
    current[changed] = repaired[changed]


def overlaps(first, second):
    """Whether two `(low, high)` windows share a sample."""
    return first[0] < second[1] and second[0] < first[1]


class SpanIndex:
    """Index half-open spans by AR frame, reporting each intersecting entry once."""

    def __init__(self):
        self.blocks = {}

    def add(self, low, high, value):
        for block in _blocks(low, high):
            self.blocks.setdefault(block, []).append((low, high, value))

    def hits(self, low, high):
        for block in _blocks(low, high):
            for start, stop, value in self.blocks.get(block, ()):
                if max(start, low) // AR_FRAME == block and overlaps((low, high), (start, stop)):
                    yield value


def _blocks(low, high):
    return range(low // AR_FRAME, (high - 1) // AR_FRAME + 1)


def waves(windows):
    """First-fit in input order, considering only earlier windows in the same blocks."""
    held = []
    occupied = SpanIndex()
    for index, (low, high) in enumerate(windows):
        busy = set(occupied.hits(low, high))
        slot = 0
        while slot in busy:
            slot += 1
        if slot == len(held):
            held.append([])
        held[slot].append(index)
        occupied.add(low, high, slot)
    return held


def _aligned(low, high, length):
    """`low`/`high` moved to AR-frame boundaries so click NMR matches the whole tape."""
    start = (low // AR_FRAME) * AR_FRAME
    stop = min(length, -(-high // AR_FRAME) * AR_FRAME)
    return start, stop


def _margin(event, start, stop, rate):
    """Samples of context either side of `[start, stop)`."""
    fade = verified_guard.fade_samples(rate)
    surround = max(1, int(round(verified_guard.SURROUND_S * rate)))
    repair = event_repair.context_margin(event, start, stop, rate)
    search = int(round(gap_similarity.SIMILARITY_CONTEXT_S * rate)) if event.get("type") in ("click", "dropout") else 0
    dropout = int(round(DROPOUT_CONTEXT_S * rate)) if event.get("type") == "dropout" else 0
    needed = (fade + surround, repair, search, dropout, HALF_WINDOW + SCORE_PAD, event_repair.BURG_CONTEXT, WIDEN_MAX)
    return max(needed)


def clip_excess(signal, event, rate, offset_db, peaks):
    """Score only real samples, keeping distant extrema separate from the masking reference."""
    start, stop = int(event["start"]), int(event["end"])
    piece = signal[start:stop]
    mask = _verified_plateau(piece, peaks)
    runs = [(start + lo, start + hi) for lo, hi in defect_clip._runs(mask) if hi - lo >= defect_levels.CLIP_MIN_RUN]
    if not runs:
        return 0.0
    missing = defect_clip.missing_overshoot(signal, runs)
    return max(0.0, defect_clip._nmr_db(signal, missing, event, rate, offset_db))


def _verified_plateau(piece, peaks):
    """A rebuilt crest elsewhere cannot clear a mapped run at its own ceiling."""
    local = (piece.max(initial=0), -piece.min(initial=0))
    mask = defect_levels.plateau(piece, local)
    if peaks is None:
        return mask
    return mask | defect_levels.plateau(piece, (max(local[0], peaks[0]), max(local[1], -peaks[1])))
