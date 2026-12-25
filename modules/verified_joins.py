"""Smooth the joins of a filled dropout: the fill's last samples beside the live programme solved from both sides.

A copied or predicted fill can meet the programme it returns to with a small step, which reads as a new click at the
hole's edge and costs the whole repair (`verified_settle`). Here the last `width` samples of the fill at one edge or at
both are solved again by least squares (LSAR) between the fill and the live programme. Nothing outside the hole moves.
"""

import numpy as np

from modules import event_repair, verified_attempts

WIDTHS = (8, 16, 32, 64, 128)
EDGES = ((False, True), (True, False), (True, True))
ORDER, CONTEXT = 32, 512


def trials(audio, event):
    """`audio` with `event`'s joins solved again, the shortest solves first."""
    for width in WIDTHS:
        for edges in EDGES:
            if width * sum(edges) < int(event["end"]) - int(event["start"]):
                yield _rejoined(audio, event, width, edges)


def _rejoined(audio, event, width, edges):
    """`audio` with `width` samples of the fill solved again at the chosen `edges` (`(start, end)`)."""
    out = np.array(audio, dtype=np.float32, copy=True)
    start, stop = int(event["start"]), int(event["end"])
    spans = ((start, start + width), (stop - width, stop))
    for chosen, span in zip(edges, spans):
        if chosen:
            for channel in verified_attempts._channels(event, out.shape[1]):
                _solve(out[:, channel], *span)
    return out


def _solve(signal, left, right):
    low = max(0, left - CONTEXT)
    window = signal[slice(low, right + CONTEXT)].astype(float)
    if event_repair.interpolate(window, left - low, right - low, ORDER):
        signal[left:right] = window[slice(left - low, right - low)]
