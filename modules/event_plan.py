"""The order the event repair takes the defect map in, and the damage each repair must not read (`event_repair`).

`two_pass_defect_repair` (off) repairs each event of the defect map on its own context window. Three rules keep one
event's repair from reading another's damage as programme:

- Gap events (clicks and dropouts) on the same channel that overlap or touch are one gap, and so are a dropout and
  a gap within `MERGE_S` of it. Repaired one after the other, the first read the second's hole as context: two
  400-sample holes side by side read 1.0 dB of SNR against 5.0 as one 800-sample event, on music. Two clicks with
  programme between them stay apart (the pending mask keeps each out of the other's fit): joined, nearby 3-sample
  clicks became Burg-sized gaps, and 8,000 random clicks in a minute took ten times as long.
- The gaps are repaired first, in time order, then the clip and crackle events in the map's order, so a crackle span's
  declick fits its model on repaired dropouts, not on holes (a dropout inside a crackle span read 2.6 dB against 5.8
  alone).
- `Damage` holds the point damage (gaps and clip runs; a crackle span runs tens of seconds and holds programme between
  its impulses) as spans sorted by their start, built once per map and searched by bisection. A gap repair leaves out
  of its fits, and solves as unknowns, the samples of every gap and clip run not yet repaired on its channel
  (`Near.pending`); the similarity copy never takes a stretch that holds any point damage on the channels it reads
  (`Near.copy_spans`). Before this the copy's exclusion list was rebuilt per event (8,000 clicks took 14.4 s against
  7.2 s without it) and held crackle spans, which turned the copy off around them on every channel.

With `two_pass_defect_repair` off nothing here runs.
"""

import bisect

import numpy as np

GAP_KINDS = ("click", "dropout")
POINT_KINDS = ("click", "dropout", "clip")
# A dropout this close to another gap on the same channel is one gap with it: the samples between two holes 2 ms apart
# are too few to fit a model on, and refilled together they keep both holes' edges as context.
MERGE_S = 0.002


def channel_key(event):
    """A hashable key for the event's channel (None for every channel)."""
    return repr(event.get("channel"))


def merged_gaps(gaps, rate, severity):
    """`gaps` (`(event, start, stop)`) in time order, those on one channel that overlap or touch joined, and a dropout
    with a gap within `MERGE_S`: the joined gap keeps the event `severity` reads higher, over the union of the spans.
    A gap on every channel (channel None) joins the gaps of any channel it reaches, and the joined gap then covers
    every channel, so no channel's hole is repaired reading the other's as context."""
    reach = int(round(MERGE_S * rate))
    merged, last = [], {}
    for item in sorted(gaps, key=lambda entry: entry[1]):
        item = _absorbed(merged, last, item, (reach, severity))
        last = _live(last, merged)
        last[channel_key(item[0])] = len(merged)
        merged.append(item)
    return [item for item in merged if item is not None]


def _absorbed(merged, last, item, rule):
    """`item` joined with each latest merged gap it reaches (those left None in `merged`); `rule` is
    `(reach, severity)`."""
    reach, severity = rule
    for index in sorted({index for index in _candidates(last, item[0]) if _reaches(merged[index], item, reach)}):
        item = _joined(merged[index], item, severity)
        merged[index] = None
    return item


def _live(last, merged):
    return {key: index for key, index in last.items() if merged[index] is not None}


def _candidates(last, event):
    """The indices of the latest merged gaps `event` could join: its own channel's and the all-channel one, or every
    channel's for an all-channel event."""
    if event.get("channel") is None:
        return list(last.values())
    return [last[key] for key in (channel_key(event), repr(None)) if key in last]


def _reaches(first, second, reach):
    return second[1] - first[2] <= _reach(first[0], second[0], reach)


def _reach(first, second, reach):
    """`reach` when either event is a dropout, else 0 (two clicks join only when they overlap or touch)."""
    return reach if "dropout" in (first.get("type"), second.get("type")) else 0


def _joined(first, second, severity):
    event = first[0] if severity(first[0]) >= severity(second[0]) else second[0]
    if first[0].get("channel") != second[0].get("channel"):
        event = {**event, "channel": None}
    return event, min(first[1], second[1]), max(first[2], second[2])


def plan(scaled, rate, severity):
    """`(items, damage)`: `scaled` (`(event, start, stop)`, non-empty spans) as `(event, start, stop, rank)`, the merged
    gaps first in time order, then the other kinds in their order; `damage` the point damage ranked the same way."""
    gaps = merged_gaps(_of_kinds(scaled, GAP_KINDS, True), rate, severity)
    items = [(event, start, stop, rank) for rank, (event, start, stop) in enumerate(gaps + _of_kinds(scaled, GAP_KINDS, False))]
    return items, Damage(_of_kinds(items, POINT_KINDS, True))


def _of_kinds(items, kinds, wanted):
    """The `items` whose event's type is in `kinds` (`wanted`) or is not, in order."""
    return [item for item in items if (item[0].get("type") in kinds) == wanted]


def _matches(channel, channels):
    """Whether damage on `channel` (None: every channel) touches a read of `channels` (None: every channel)."""
    return channel is None or channels is None or channel in channels


class Damage:
    """The point damage of a map as `(start, stop, rank, channel)` spans in the audio's samples, sorted by start."""

    def __init__(self, items):
        spans = sorted((start, stop, rank, event.get("channel")) for event, start, stop, rank in items)
        self.spans = spans
        self.starts = [span[0] for span in spans]
        self.longest = max((span[1] - span[0] for span in spans), default=0)

    def near(self, bounds):
        """The spans reaching into `bounds` (`(low, high)`, absolute samples)."""
        low, high = bounds
        first = bisect.bisect_left(self.starts, low - self.longest)
        last = bisect.bisect_left(self.starts, high)
        return [span for span in self.spans[first:last] if span[1] > low]


class Near:
    """One event's view of the map's damage: `damage`, the event's `rank`, and `offset`, the absolute sample of the
    audio the event is repaired in (its context window)."""

    def __init__(self, damage, rank, offset=0):
        self.damage, self.rank, self.offset = damage, rank, offset

    def _spans(self, bounds):
        low, high = bounds
        return self.damage.near((self.offset + low, self.offset + high))

    def pending(self, bounds, channel):
        """A boolean mask over `bounds` (`(low, high)` in the audio's samples) of the damage on `channel` not yet
        repaired (ranked after the event); None when there is none."""
        low, high = bounds
        mask = np.zeros(high - low, dtype=bool)
        base = self.offset + low
        for start, stop, rank, other in self._spans(bounds):
            if rank > self.rank and _matches(other, (channel,)):
                mask[slice(max(start - base, 0), max(stop - base, 0))] = True
        return mask if mask.any() else None

    def copy_spans(self, bounds, channels):
        """The other events' point damage on `channels` (None: every channel) reaching into `bounds`, as `(lo, hi)`
        relative to `bounds[0]`: what a similarity copy never takes, repaired or not."""
        base = self.offset + bounds[0]
        spans = self._spans(bounds)
        return [(start - base, stop - base) for start, stop, rank, other in spans if rank != self.rank and _matches(other, channels)]
