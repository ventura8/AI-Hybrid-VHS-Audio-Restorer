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


def merged_gaps(gaps, rate, severity, channels=None):
    """`gaps` (`(event, start, stop)`) joined channel by channel, in time order: on each channel the gaps that overlap
    or touch are one, and so are a dropout and a gap within `MERGE_S` of it. A gap on every channel (channel None)
    takes part on each channel: where it joins a channel's gap, the joined gap covers that channel only, and the other
    channels keep its own span, so a clean channel is never refilled over another channel's hole. A joined gap keeps
    the event `severity` reads higher, over the union of the spans, and the joining is a fixpoint (any order of the
    input gives the same gaps). `channels` is the audio's channel count; without it the channels the gaps name."""
    ordered = sorted(gaps, key=lambda entry: entry[1])
    lanes = _lanes(ordered, channels)
    seen = {}
    for lane in lanes:
        for members in _lane_groups(ordered, lane, int(round(MERGE_S * rate))):
            seen.setdefault(tuple(members), []).append(lane)
    merged = [_emitted(ordered, members, on, (len(on) == len(lanes), severity)) for members, on in seen.items()]
    return [item for _, item in sorted(_flat(merged), key=lambda entry: entry[0])]


def _lanes(ordered, channels):
    """The channels the gaps are joined on: every channel of the audio, or those the gaps name (None alone without)."""
    if channels:
        return list(range(channels))
    named = sorted({item[0]["channel"] for item in ordered if isinstance(item[0].get("channel"), int)})
    return named or [None]


def _lane_groups(ordered, lane, reach):
    """The index lists of the joined gaps on `lane` (its own gaps and the all-channel ones), by a sweep over the
    starts: each gap joins every open group it reaches, and a group past every later gap's reach closes."""
    done, active = [], []
    for index, item in enumerate(ordered):
        if item[0].get("channel") in (lane, None):
            done, active = _swept((done, active), index, item, reach)
    return [sorted(group[2]) for group in done + active]


def _swept(state, index, item, reach):
    """`state` (`(closed groups, open groups)`) after the gap `item` (at `index`) joined the open groups it reaches."""
    done, active = state
    event, start, stop = item
    done = done + [group for group in active if start - group[0] > reach]
    active = [group for group in active if start - group[0] <= reach]
    dropout = event.get("type") == "dropout"
    hits = [group for group in active if _reaches(group, start, (dropout, reach))]
    return done, [group for group in active if group not in hits] + [_combined(hits, (index, stop, dropout))]


def _reaches(group, start, rule):
    """Whether a gap starting at `start` joins `group` (`[stop, the latest dropout's stop, indices]` with the stop
    first): it overlaps or touches it, or it or a member is a dropout within `reach`. `rule` is `(dropout, reach)`."""
    dropout, reach = rule
    return start - group[0] <= (reach if dropout else 0) or start - group[1] <= reach


def _combined(hits, member):
    """One group from the groups `hits` and the gap `member` (`(index, stop, dropout)`)."""
    index, stop, dropout = member
    group = [stop, stop if dropout else -np.inf, [index]]
    for hit in hits:
        group = [max(group[0], hit[0]), max(group[1], hit[1]), group[2] + hit[2]]
    return group


def _emitted(ordered, members, lanes, rule):
    """The joined gap of `members` (indices into `ordered`) on `lanes`, as `(sort key, item)` pairs: one all-channel
    gap when only all-channel gaps joined and they did on every channel (`rule` is `(every lane, severity)`), else
    one gap per lane."""
    whole, severity = rule
    items = [ordered[index] for index in members]
    event, span = _union(items, severity)
    if whole and all(item[0].get("channel") is None for item in items):
        lanes = [None]
    return [((span[0], members[0], position), (_on(event, lane), *span)) for position, lane in enumerate(lanes)]


def _union(items, severity):
    """The event `severity` reads highest among `items` (the first on a tie) and the union of their spans."""
    event = max((item[0] for item in items), key=severity)
    return event, (min(item[1] for item in items), max(item[2] for item in items))


def _on(event, lane):
    return event if event.get("channel") == lane else {**event, "channel": lane}


def _flat(nested):
    return [entry for entries in nested for entry in entries]


def plan(scaled, rate, severity, channels=None):
    """`(items, damage)`: `scaled` (`(event, start, stop)`, non-empty spans) as `(event, start, stop, rank)`, the merged
    gaps first in time order, then the other kinds in their order; `damage` the point damage ranked the same way.
    `channels` is the audio's channel count (`merged_gaps`)."""
    gaps = merged_gaps(_of_kinds(scaled, GAP_KINDS, True), rate, severity, channels)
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
