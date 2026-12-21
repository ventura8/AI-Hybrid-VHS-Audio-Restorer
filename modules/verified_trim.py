"""Trim over-wide mapped crackle spans to their dense click cluster before verified repair."""

import numpy as np

from modules import defect_impulses

CRACKLE_GAP_FACTOR = 3.0
# Samples of context either side of the span the detector reads; the whole tape is never rescanned per event.
CONTEXT_FRAMES = 4


def trim_event(event, audio, rate):
    """`event`, with an over-wide crackle span trimmed to its dense click cluster."""
    if event.get("type") != "crackle":
        return event
    clicks = _crackle_members(event, audio, rate)
    span = dense_click_span(clicks)
    return event if span is None else {**event, "start": span[0], "end": span[1]}


def _crackle_members(event, audio, rate):
    """Clicks the detector still finds inside a mapped crackle span on its channel."""
    start, stop = int(event["start"]), int(event["end"])
    channel = event.get("channel")
    if not isinstance(channel, int) or isinstance(channel, bool) or channel < 0 or channel >= audio.shape[1]:
        return []
    frame, pad = defect_impulses.AR_FRAME, CONTEXT_FRAMES * defect_impulses.AR_FRAME
    low, high = max(0, start - pad) // frame * frame, stop + pad
    samples = np.asarray(audio[low:high, channel], dtype=np.float64)
    return defect_impulses.click_events(samples, rate, low, (start, stop), channel)


def dense_click_span(clicks):
    """`(start, end)` of the longest run whose consecutive gaps stay within `CRACKLE_GAP_FACTOR` of the median."""
    if len(clicks) < 2:
        return None
    starts = [int(click["start"]) for click in clicks]
    ends = [int(click["end"]) for click in clicks]
    gaps = np.diff(starts)
    best = _longest_gap_run(gaps, max(float(np.median(gaps)) * CRACKLE_GAP_FACTOR, 1.0))
    left, right = best
    return (starts[left], ends[right - 1]) if right > left else None


def _longest_gap_run(gaps, limit):
    """`(lo, hi)` index run of `gaps` where every gap is at most `limit`."""
    lo, best = 0, (0, 1)
    for index, gap in enumerate(gaps):
        if gap > limit:
            best = _longer_run(best, (lo, index + 1))
            lo = index + 1
    return _longer_run(best, (lo, len(gaps) + 1))


def _longer_run(held, candidate):
    """The `(lo, hi)` run that covers more clicks."""
    return candidate if candidate[1] - candidate[0] > held[1] - held[0] else held
