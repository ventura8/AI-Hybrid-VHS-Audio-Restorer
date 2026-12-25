"""Recover digital mutes absent from a shared pass-one map during verified repair."""

import numpy as np

from modules import defect_levels, verified_window
from modules.azimuth_shift import at_map_rate
from modules.defect_impulses import make_event, true_runs


def missing(audio, rate, events, delays=(0, 0)):
    """Propose only exact all-channel silence bracketed by live programme.

    `delays`, the samples the azimuth correction moved each channel by, places the mute on each channel: the silence
    the channels share is shorter than either one's by the difference.
    """
    mapped = _mapped(events)
    found = [gap for gap in _gaps(audio, rate) if not any(mapped.hits(gap[0], gap[1]))]
    return [event for gap in found for event in _per_channel(_event(*gap), delays)]


def unmapped(audio, rate, events, asked):
    """`missing` where `asked`, `(wanted, channel delays)`, wants mutes the map does not name; none otherwise."""
    wanted, delays = asked
    return missing(audio, rate, events, at_map_rate(delays, {"sample_rate": rate})) if wanted else []


def _mapped(events):
    index = verified_window.SpanIndex()
    for event in events:
        if event["type"] == "dropout":
            index.add(event["start"], event["end"], True)
    return index


def _per_channel(event, delays):
    """The shared silence as one event, or as one per channel where unequal delays moved its edges apart."""
    if delays[0] == delays[1]:
        return [event]
    late, early = max(delays), min(delays)
    start, end = event["start"] - late, event["end"] - early
    return [{**event, "channel": index, "start": start + delay, "end": end + delay} for index, delay in enumerate(delays)]


def _event(start, stop, floor):
    depth = floor - defect_levels.LEVEL_FLOOR_DBFS
    return make_event("dropout", start, stop, None, depth, {"floor_db": floor})


def max_samples(rate):
    """The longest silent run `missing` and `planned_repair` treat as a dropout (250 ms)."""
    return int(rate) // 4


def _gaps(audio, rate):
    """Own each run by its first sample, with lookahead for a complete right edge."""
    minimum = max(1, round(rate * defect_levels.DROPOUT_FRAME_S))
    maximum = max_samples(rate)
    for base in range(0, len(audio), rate):
        for start, stop in _runs(audio, base, rate, maximum):
            if minimum <= stop - start <= maximum:
                floor = _shoulders(audio, start, stop, rate)
                if floor > defect_levels.MUTE_DBFS + defect_levels.DROPOUT_DEPTH_DB:
                    yield start, stop, floor


def _runs(audio, base, rate, maximum):
    low = max(0, base - 1)
    block = audio[slice(low, base + rate + maximum)]
    for left, right in true_runs(np.all(block == 0, axis=1)):
        if base <= low + left < base + rate and left and right < len(block):
            yield low + left, low + right


def _shoulders(audio, start, stop, rate):
    """Use the quieter flank so a transition into digital silence cannot supply both sides."""
    width = max(1, round(rate * defect_levels.DROPOUT_COARSE_S))
    left = audio[slice(max(0, start - width), start)]
    right = audio[slice(stop, stop + width)]
    power = min(np.mean(side.astype(np.float64) ** 2) for side in (left, right))
    return float(10 * np.log10(power + 1e-30))
