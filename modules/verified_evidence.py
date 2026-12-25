"""Require local waveform evidence before repairing detector proposals."""

import numpy as np

from modules import defect_levels, event_repair, verified_dropouts, verified_guard, verified_trim, verified_window
from modules.ear import hum_line


def confirmed(events, audio, rate):
    """Keep isolated impulses and give each dense train a single repair."""
    clicks = _clicks(events, audio, rate)
    other = [event for event in events if _supported(event, audio, rate)]
    refined = [_tone_edges(_held_edges(event, audio, rate), audio, rate) for event in other]
    grouped = _clusters(refined, clicks)
    return [_join_margin(event, len(audio)) for event in grouped]


def _join_margin(event, frames):
    """Include one sample of overlap for an isolated impulse whose tail may cancel a programme slope."""
    if event["type"] == "click" and "peak" in (event.get("meta") or {}):
        return {**event, "end": min(frames, event["end"] + 1)}
    return event


def _held_edges(event, audio, rate):
    """Stop a digital hold at the first changing sample, even on quiet programme.

    Whether to trim is read on every channel at once; the edges are the event's own channel's. The azimuth delay
    moves one side of a shared mute, and the edge both sides share would leave up to 1 ms of it unrepaired.
    """
    if event["type"] != "dropout":
        return event
    start, stop = event["start"], event["end"]
    width = max(1, round(0.001 * rate))
    if stop - start < width:
        return event
    left, right = _hold_margins(audio[start:stop])
    if max(left, right) > width or stop - start - left - right < width:
        return event
    left, right = _hold_margins(_own_channel(audio[start:stop], event))
    return {**event, "start": start + left, "end": stop - right}


def _own_channel(samples, event):
    """The columns of `samples` the event is mapped on."""
    channel = event.get("channel")
    return samples if channel is None else samples[:, [channel]]


def _hold_margins(samples):
    """The samples before and after the constant run around the centre of `samples`."""
    middle = len(samples) // 2
    value = samples[middle]
    return _held_margin(samples[:middle][::-1], value), _held_margin(samples[middle:], value)


def _held_margin(samples, value):
    """Number of samples past the end of a constant run, scanning from its centre."""
    changed = np.flatnonzero(np.any(samples != value, axis=1))
    return len(samples) - int(changed[0]) if len(changed) else 0


def _clicks(events, audio, rate):
    proposals = [event for event in events if event["type"] == "click"]
    mapped = _click_index(proposals)
    clicks = []
    for event in _members(proposals, audio):
        confirmed_click = _impulse(event, audio, rate, mapped)
        if confirmed_click is not None:
            clicks.append(confirmed_click)
    return clicks


def _members(proposals, audio):
    """Recheck separated slope reversals inside each detector group, retaining its original background mask."""
    for event in proposals:
        yield event
        if "peak" in (event.get("meta") or {}):
            yield from _later_impulses(event, audio)


def _later_impulses(event, audio):
    """Scan in bounded blocks. One confirmation core already covers the first impulse and its ringing."""
    start, stop = event["start"], event["end"]
    for low in range(start + 10, stop, 1024):
        high = min(stop, low + 1024)
        samples = audio[slice(low - 1, high + 1), event["channel"]].astype(float)
        slopes = np.diff(samples)
        for index in np.flatnonzero(slopes[:-1] * slopes[1:] < 0):
            at = low + int(index)
            if at >= start + 10:
                yield {**event, "start": at, "meta": {**event["meta"], "peak": at}}
                start = at


def _click_index(proposals):
    mapped = verified_window.SpanIndex()
    for event in proposals:
        mapped.add(event["start"], event["end"], event)
    return mapped


def _supported(event, audio, rate):
    check = _CHECKS.get(event["type"])
    return event["type"] != "click" if check is None else check(event, audio, rate)


def _hum_supported(event, audio, rate):
    return "spans" not in (event.get("meta") or {}) or _coherent(event, audio, rate)


def _clip_supported(event, audio, _rate):
    if "samples" not in (event.get("meta") or {}):
        return True
    values = audio[slice(event["start"], event["end"]), event["channel"]]
    if len(values) < defect_levels.CLIP_MIN_RUN:
        return False
    peak = np.max(np.abs(values))
    return bool(peak > 0 and np.ptp(values) <= defect_levels.CLIP_FLAT * peak)


_CHECKS = {"hum": _hum_supported, "clip": _clip_supported, "dropout": verified_dropouts.supported}


def _coherent(event, audio, rate):
    """A mains line keeps its phase across short blocks even when speech dominates."""
    signal = audio[slice(event["start"], event["end"])].mean(axis=1)
    width = max(1, int(rate * 0.2))
    count = len(signal) // width
    if count < 4:
        return True
    blocks = signal[: count * width].reshape(count, width)
    phase = 2j * np.pi * event["meta"]["mains_hz"] * np.arange(width) / rate
    lines = blocks @ (np.hanning(width) * np.exp(phase))
    amplitude = 4 * np.abs(lines) / width
    rms = np.sqrt(np.mean(blocks**2, axis=1))
    persistent = np.median(amplitude - 0.05 * rms) > 0
    return persistent and _steady_line(lines, width / rate, event["meta"]["mains_hz"])


def _steady_line(lines, block_s, nominal):
    """Search the phase ramp across blocks within the ear's mains refinement range."""
    # Mixing restarts at each block. Account for fractional cycles at unusual rates.
    times = np.arange(len(lines)) * block_s
    baseband = lines * np.exp(2j * np.pi * nominal * times)
    size = 8 * len(lines)
    offsets = np.fft.fftfreq(size, block_s)
    spectrum = np.fft.fft(baseband, size)
    radius = max(hum_line.READ_MIN_HZ, nominal * hum_line.READ_REL)
    return np.max(np.abs(spectrum[np.abs(offsets) <= radius])) > 0.65 * np.abs(lines).sum()


def _background(diff, base, event, mapped):
    """Exclude differences touching any mapped group, including the group under test."""
    values = np.diff(diff, 2)
    if mapped is None:
        return values
    keep = np.ones(len(values), dtype=bool)
    for other in mapped.hits(base, base + len(diff) + 1):
        if other["channel"] == event["channel"]:
            keep[slice(max(0, other["start"] - base - 3), other["end"] - base)] = False
    return values[keep]


def _impulse(event, audio, rate, mapped=None):
    """Reject smooth steps and programme attacks without an isolated slope reversal."""
    if "peak" not in (event.get("meta") or {}):
        return event
    start = event["start"]
    pad = max(32, round(0.006 * rate))
    low = max(0, start - pad)
    samples = audio[slice(low, start + pad), event["channel"]]
    diff = np.diff(samples.astype(float))
    left = max(0, start - low - 2)
    core = diff[slice(left, left + 12)]
    before = _background(diff[:left], low, event, mapped)
    after = _background(diff[slice(left + 12, None)], low + left + 12, event, mapped)
    outside = np.concatenate((before, after))
    if min(len(outside), len(core)) == 0:
        return None
    if min(core.max(), -core.min()) < 0.35 * np.abs(core).max():
        return None
    return _isolated(event, core, outside, low + left)


def _isolated(event, core, outside, base):
    """Locate the onset and ringing tail by slope relative to neighbouring samples."""
    curvature = np.abs(np.diff(core, 2))
    background = np.abs(outside)
    if curvature.max(initial=0) <= max(6 * background.max(initial=0), 1.5 * np.abs(core).max()):
        return None
    # The final difference that includes a ringing sample starts on that sample.
    # A slope alone can cancel against the ongoing programme at the trailing edge.
    hits = np.flatnonzero(curvature > max(0.01 * curvature.max(), 6 * np.median(background)))
    if not len(hits):
        return None
    stop = base + int(hits[-1]) + 1
    return {**event, "end": max(event["start"] + 1, stop)}


def _clusters(events, clicks):
    indexed = verified_window.SpanIndex()
    for click in clicks:
        indexed.add(click["start"], click["start"] + 1, click)
    result = []
    for event in events:
        if not _detected_train(event):
            result.append(event)
            continue
        span = _train(event, indexed.hits(event["start"], event["end"]))
        if span is not None:
            result.append({**event, "start": span[0], "end": span[1]})
    return result + _singles(clicks, result)


def _detected_train(event):
    return event["type"] == "crackle" and "clicks" in (event.get("meta") or {})


def _train(event, clicks):
    members = [item for item in clicks if _inside(item, event)]
    return verified_trim.dense_click_span(members) if len(members) >= 3 else None


def _singles(clicks, result):
    trains = verified_window.SpanIndex()
    for event in result:
        if event["type"] == "crackle":
            trains.add(event["start"], event["end"], event)
    return [item for item in clicks if not _covered(item, trains)]


def _covered(item, events):
    return any(_inside(item, event) for event in events.hits(item["start"], item["start"] + 1))


def _inside(item, event):
    return item["channel"] == event["channel"] and event["start"] <= item["start"] < event["end"]


def interpolate_train(audio, event, rate):
    """Fill just the isolated transients in a train, leaving the intervening programme intact."""
    start, stop = event["start"], event["end"]
    out = audio.copy()
    channels = range(audio.shape[1]) if event["channel"] is None else [event["channel"]]
    for channel in channels:
        _fill_train(out[:, channel], start, stop, rate)
    return out


def _fill_train(signal, start, stop, rate):
    """Localise spikes by third differences, then predict across each short gap."""
    low, high = max(0, start - 3), min(len(signal), stop + 3)
    residual = np.abs(np.diff(signal[low:high].astype(float), 3))
    threshold = max(12 * np.median(residual), 0.02 * residual.max(initial=0))
    hits = np.flatnonzero(residual > threshold)
    if not len(hits):
        return
    for run in np.split(hits, np.flatnonzero(np.diff(hits) > 4) + 1):
        # Each damaged sample contributes to four consecutive third differences.
        left = max(start, low + int(run[0]) + 3)
        right = min(stop, low + int(run[-1]) + 1)
        _fill_spike(signal, left, right, rate)


def _fill_spike(signal, left, right, rate):
    if not 0 < right - left <= max(8, round(rate * 0.001)):
        return
    pad = max(96, round(rate * 0.004))
    low = max(0, left - pad)
    window = signal[slice(low, right + pad)].astype(float)
    if event_repair.interpolate(window, left - low, right - low, 16):
        signal[left:right] = window[slice(left - low, right - low)]


def _tone_edges(event, audio, rate):
    """Trim coarse detector blocks to sustained, phase-consistent mains energy."""
    meta = event.get("meta") or {}
    if event["type"] != "hum":
        return event
    if "spans" not in meta:
        return event
    signal = audio[slice(event["start"], event["end"])].mean(axis=1)
    width = max(1, round(rate / 10))
    if len(signal) < 8 * width:
        return event
    return _stable_span(signal, width, rate, event)


def _stable_span(signal, width, rate, event):
    meta = event["meta"]
    left = _quiet_prefix(signal, width, rate, meta["mains_hz"])
    right = _quiet_prefix(signal[::-1], width, rate, meta["mains_hz"])
    if left + right >= len(signal) - width:
        return event
    return {**event, "start": event["start"] + left, "end": event["end"] - right}


def _quiet_prefix(signal, width, rate, hz):
    """Require a stable phasor before trimming. Leave drifting tones to the tracker."""
    blocks = signal[: len(signal) // width * width].reshape(-1, width)
    phase = 2j * np.pi * hz / rate
    lines = (blocks @ np.exp(phase * np.arange(width))) * np.exp(phase * width * np.arange(len(blocks)))
    centre = np.median(lines.real) + 1j * np.median(lines.imag)
    matches = np.abs(lines - centre) <= 0.45 * abs(centre)
    if np.mean(matches) < 0.6:
        return 0
    runs = np.flatnonzero(matches[:-2] & matches[1:-1] & matches[2:])
    if not runs.size:
        return 0
    return _line_onset(signal, width, phase, centre, int(runs[0]), rate)


def _smooth_costs(costs, phase):
    """Average over a mains cycle so a single voiced peak cannot place the onset."""
    radius = min(len(costs), round(np.pi / phase.imag))
    padded = np.pad(costs, radius, mode="edge")
    sums = np.cumsum(np.r_[0.0, padded])
    length = 2 * radius + 1
    return (sums[length:] - sums[:-length]) / length


def _line_onset(signal, width, phase, centre, block, rate):
    """Locate a partial block against the stable interior phasor, without fitting speech at the edge."""
    edge = block * width
    low = max(0, edge - width)
    samples = signal[slice(low, edge + width)]
    tone = (2.0 / width) * (centre * np.exp(-phase * np.arange(low, edge + width))).real
    energy = tone @ tone
    if energy <= 0.0:
        return edge
    # The cumulative change in squared error between leaving samples alone and subtracting the line.
    costs = np.cumsum(tone * (2 * samples - tone))
    costs = _smooth_costs(costs, phase)
    best = int(np.argmin(costs)) + 1
    old = costs[edge - low - 1] if edge > low else costs[0]
    # Keep a stable boundary unless moving it saves at least one fade of line energy.
    fade = verified_guard.fade_samples(rate)
    if old - costs[best - 1] <= energy * fade / len(samples):
        return edge
    # Spend the uncertainty inside the hum so the ramp does not spill into clean programme.
    return low + min(len(samples), best + fade + round(np.pi / phase.imag))
