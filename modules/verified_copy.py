"""Whole-tape similarity copy for verified repair: a coarse envelope index, then a full-rate refine.

A 4 s neighbourhood misses a match that sits farther along the tape. Scoring every sample of a
35 min side once per event is too slow. The index keeps a 1 kHz envelope of each channel; each
event takes the best coarse hits, refines them at full rate, and also keeps the 4 s search.
"""

import numpy as np

from modules import gap_similarity

COARSE_HZ = 1000.0
COARSE_HOP_S = 0.010
TOP_K = 8
REFINE_S = 0.020
EXCLUDE_KINDS = frozenset({"click", "dropout", "crackle", "clip"})


def plans(audio, events, rate):
    """Per-event `(gap, channels)` copy fills, or None, searching the whole tape."""
    index = _index(audio, rate)
    exclude = _exclude(events)
    return [_plan(audio, event, rate, index, exclude) for event in events]


def plan_one(audio, event, rate, exclude=()):
    """One event's copy fill from the whole tape, or None."""
    return _plan(audio, event, rate, _index(audio, rate), exclude)


def _index(audio, rate):
    """Per-channel coarse envelopes of `audio`."""
    hop = max(1, int(round(rate / COARSE_HZ)))
    return [_envelope(audio[:, channel], hop) for channel in range(audio.shape[1])], hop


def _envelope(channel, hop):
    """Mean absolute value of `channel` in blocks of `hop`."""
    usable = len(channel) - (len(channel) % hop)
    if usable < hop:
        return np.abs(np.asarray(channel, dtype=np.float64))
    blocks = channel[:usable].reshape(-1, hop)
    envelope = np.empty(len(blocks))
    batch_size = max(1, 65536 // hop)
    for start in range(0, len(blocks), batch_size):
        batch = slice(start, start + batch_size)
        envelope[batch] = np.mean(np.abs(blocks[batch], dtype=np.float64), axis=1)
    return envelope


def _exclude(events):
    """Mapped damage spans a copy must not read."""
    return [(int(event["start"]), int(event["end"])) for event in events if event.get("type") in EXCLUDE_KINDS]


def _plan(audio, event, rate, index, exclude):
    """`(gap, channels)` fill for `event`, or None when no channel finds a match."""
    if event.get("type") not in ("click", "dropout"):
        return None
    start, stop = int(event["start"]), int(event["end"])
    fill = np.array(audio[start:stop], dtype=np.float32, copy=True)
    changed = False
    for channel in _channels(event, audio.shape[1]):
        if _copy_channel(audio, fill, channel, event, rate, index, exclude):
            changed = True
    return fill if changed else None


def _copy_channel(audio, fill, channel, event, rate, index, exclude):
    """Copy the best match into `fill[:, channel]`; True when that channel changed."""
    start, stop = int(event["start"]), int(event["end"])
    envelopes, hop = index
    best = _best_start(audio[:, channel], start, stop, rate, envelopes[channel], hop, exclude)
    if best is None:
        return False
    low, high = _copy_span(len(audio), start, stop, best, rate)
    window = np.array(audio[low:high, channel], dtype=np.float64, copy=True)
    if not gap_similarity.copy_from(window, start - low, stop - low, rate, best - low, None):
        return False
    fill[:, channel] = window[slice(start - low, stop - low)].astype(np.float32)
    return True


def _copy_span(length, start, stop, best, rate):
    """`(low, high)` covering the gap, the match, and each neighbourhood."""
    neighbour = gap_similarity.neighbour_samples(rate)
    count = stop - start
    low = max(0, min(start, best) - neighbour)
    high = min(length, max(stop, best + count) + neighbour)
    return low, high


def _best_start(channel, start, stop, rate, envelope, hop, exclude):
    """The best full-rate start from the 4 s search and the coarse index, or None."""
    local = _local_best(channel, start, stop, rate, exclude)
    remote = _remote_best(channel, start, stop, rate, envelope, hop, exclude)
    return _better(channel, start, stop, rate, local, remote)


def _local_best(channel, start, stop, rate, exclude):
    """The best start inside the 4 s neighbourhood, or None."""
    margin = int(round(gap_similarity.SIMILARITY_CONTEXT_S * rate))
    low, high = max(0, start - margin), min(len(channel), stop + margin)
    window = np.asarray(channel[low:high], dtype=np.float64)
    shifted = [(max(0, lo - low), min(high - low, hi - low)) for lo, hi in exclude]
    found = gap_similarity.best_start(window, start - low, stop - low, rate, shifted)
    return None if found is None else found + low


def _remote_best(channel, start, stop, rate, envelope, hop, exclude):
    """The best refined coarse hit, or None."""
    coarse = _coarse_hits(envelope, start, stop, hop, rate, exclude)
    refined = [_refine(channel, start, stop, rate, hit, exclude) for hit in coarse]
    return _best_scored(channel, start, stop, rate, refined)


def _coarse_hits(envelope, start, stop, hop, rate, exclude):
    """Full-rate starts of the top coarse envelope matches."""
    neighbour = max(1, int(round(gap_similarity.NEIGHBOUR_S * COARSE_HZ)))
    count = max(1, int(round((stop - start) / float(hop))))
    c_start, c_stop = start // hop, start // hop + count
    if c_start < neighbour or c_stop + neighbour > len(envelope):
        return []
    starts, score = gap_similarity.scores(envelope, c_start, c_stop, neighbour, _coarse_exclude(exclude, hop))
    return [] if score.size == 0 else _top_starts(starts, score, hop)


def _coarse_exclude(exclude, hop):
    """`exclude` spans on the coarse timeline."""
    return [(lo // hop, int(np.ceil(hi / float(hop)))) for lo, hi in exclude]


def _refine(channel, start, stop, rate, guess, exclude):
    """The best full-rate start within `REFINE_S` of `guess`, or None."""
    radius = max(1, int(round(REFINE_S * rate)))
    neighbour = gap_similarity.neighbour_samples(rate)
    best, held = None, None
    low = max(neighbour, guess - radius)
    high = min(len(channel) - (stop - start) - neighbour, guess + radius)
    for candidate in range(low, high + 1):
        best, held = _keep_refine(channel, start, stop, rate, candidate, exclude, best, held)
    return best


def _keep_refine(channel, start, stop, rate, candidate, exclude, best, held):
    """`(best, held)` after considering one refine candidate."""
    score = _score_at(channel, start, stop, rate, candidate)
    neighbour = gap_similarity.neighbour_samples(rate)
    if score is None or not _clear(candidate, stop - start, neighbour, start, stop, exclude):
        return best, held
    if held is None or score > held:
        return candidate, score
    return best, held


def _score_at(channel, start, stop, rate, candidate):
    """Neighbourhood correlation of `candidate`, or None when it cannot be read."""
    neighbour = gap_similarity.neighbour_samples(rate)
    count = stop - start
    if candidate < neighbour or candidate + count + neighbour > len(channel):
        return None
    pre = np.asarray(channel[slice(start - neighbour, start)], dtype=np.float64)
    post = np.asarray(channel[slice(stop, stop + neighbour)], dtype=np.float64)
    cpre = np.asarray(channel[slice(candidate - neighbour, candidate)], dtype=np.float64)
    cpost = np.asarray(channel[slice(candidate + count, candidate + count + neighbour)], dtype=np.float64)
    denom = np.sqrt((pre @ pre + post @ post) * (cpre @ cpre + cpost @ cpost))
    if denom <= 1e-12:
        return None
    return float((pre @ cpre + post @ cpost) / denom)


def _clear(candidate, count, neighbour, start, stop, exclude):
    """Whether `candidate`'s run is clear of the gap and of `exclude`."""
    low, high = candidate - neighbour, candidate + count + neighbour
    if not (high <= start - neighbour or low >= stop + neighbour):
        return False
    return all(high <= lo or low >= hi for lo, hi in exclude)


def _better(channel, start, stop, rate, first, second):
    """The higher-scoring of two starts, either of which may be None."""
    return _best_scored(channel, start, stop, rate, (first, second), 0.35)


def _best_scored(channel, start, stop, rate, starts, minimum=0.0):
    """The highest-scoring start in `starts` that clears `minimum`, or None."""
    scored = [_scored_start(channel, start, stop, rate, item, minimum) for item in starts]
    scored = [item for item in scored if item is not None]
    return max(scored, key=lambda item: item[1])[0] if scored else None


def _scored_start(channel, start, stop, rate, item, minimum):
    """`(start, score)` when `item` clears `minimum`, else None."""
    if item is None:
        return None
    score = _score_at(channel, start, stop, rate, item)
    return None if score is None or score < minimum else (item, score)


def _top_starts(starts, score, hop):
    """Full-rate starts of the top coarse scores."""
    order = np.argsort(score)[::-1][:TOP_K]
    return [int(starts[index]) * hop for index in order if float(score[index]) >= 0.25]


def _channels(event, count):
    """The channels `event` covers."""
    channel = event.get("channel")
    if channel is None:
        return range(count)
    return [channel] if isinstance(channel, int) and not isinstance(channel, bool) and 0 <= channel < count else []
