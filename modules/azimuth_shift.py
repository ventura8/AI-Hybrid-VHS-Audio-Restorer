"""The defect map's events moved by the azimuth delay the pre-conditioning applied to each channel.

Pass 1 maps the raw tape, but the repairs run on the pre-conditioned audio, where the azimuth correction
(`filters._append_azimuth_and_declip`) delays one channel by `round(|azimuth_delay_ms| x 44.1)` samples with ffmpeg's
`adelay` (`NS|0` delays the left channel for a positive skew, `0|NS` the right for a negative one; up to about 1 ms).
Scaling by the sample rate does not move an event by that, so each channel's event positions are shifted by its own
delay here (counted in 44.1 kHz samples, so scaled to the map's own `sample_rate`): an event on one channel by that
channel's delay, an event on the mix (`channel` None) split into one event per channel when the two delays differ.
With no delay the map is returned as it is, so every output without an azimuth correction keeps its bytes.
"""

from .filters import AZIMUTH_SAMPLE_RATE

STEREO = 2


def channel_delays(strategy):
    """`(left, right)`: the samples `adelay` delays each channel by under the strategy's pre-conditioning."""
    milliseconds = _milliseconds(strategy)
    samples = round(abs(milliseconds) * AZIMUTH_SAMPLE_RATE / 1000)
    return samples * (milliseconds > 0), samples * (milliseconds < 0)


def _milliseconds(strategy):
    """The strategy's pre-conditioning azimuth delay in ms (0 without one)."""
    if not isinstance(strategy, dict):
        return 0.0
    settings = strategy.get("precondition_filters")
    if not isinstance(settings, dict):
        return 0.0
    return float(settings.get("azimuth_delay_ms") or 0.0)


def shift_map(defect_map, strategy):
    """`defect_map` with each event moved by its channel's delay (the module docstring); the map itself without one."""
    return shift_by(defect_map, channel_delays(strategy))


def shift_by(defect_map, delays):
    """`defect_map` with each event moved by its channel's of `delays` (samples at `AZIMUTH_SAMPLE_RATE`)."""
    if not any(delays) or not isinstance(defect_map, dict):
        return defect_map
    return {**defect_map, "events": _shifted_events(defect_map.get("events") or (), at_map_rate(delays, defect_map))}


def at_map_rate(delays, defect_map):
    """`delays` (samples at `AZIMUTH_SAMPLE_RATE`, as `adelay` applies them) in samples at the map's own rate."""
    try:
        rate = float(defect_map.get("sample_rate") or AZIMUTH_SAMPLE_RATE)
    except (TypeError, ValueError):
        rate = float(AZIMUTH_SAMPLE_RATE)
    if rate == AZIMUTH_SAMPLE_RATE:
        return delays
    return tuple(int(round(delay * rate / AZIMUTH_SAMPLE_RATE)) for delay in delays)


def _shifted_events(events, delays):
    return [moved for event in events for moved in _shifted(event, delays)]


def _shifted(event, delays):
    """The event on the pre-conditioned audio: one event, or one per channel for a mix event under unequal delays."""
    if not _has_span(event):
        return [event]
    if event.get("channel") is None:
        return [_moved({**event, "channel": index}, delays[index]) for index in range(STEREO)]
    return [_moved(event, _channel_delay(event["channel"], delays))]


def _channel_delay(channel, delays):
    return delays[channel] if isinstance(channel, int) and 0 <= channel < STEREO else 0


def _has_span(event):
    return isinstance(event, dict) and isinstance(event.get("start"), int) and isinstance(event.get("end"), int)


def _moved(event, delay):
    return {**event, "start": event["start"] + delay, "end": event["end"] + delay}
