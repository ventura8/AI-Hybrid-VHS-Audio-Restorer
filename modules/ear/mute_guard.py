"""R1's analog mute guard: a window whose source holds a mute reads no spectral balance.

Shared by the harness runner (`scripts/restoration_quality/runner.py`) and the app's ear judge
(`modules/ear/judge.py`, `modules/ear/judge_tape.py`), so both read the same floor and skip the same windows.
"""

import numpy as np

from modules.ear import audio_io, balance_metrics, dsp_metrics, pause_metrics

MUTE_FRAME_S = pause_metrics.FRAME_S
MUTE_FLOOR_PERCENTILE = 10.0
MUTE_MEDIAN_WINDOWS = 7
MUTE_SPAN_PERCENTILE = 25.0
MUTE_MARGIN_DB = 15.0
MUTE_MAX_SHARE = 0.05
# `median_floor_db`'s percentile method: the mean of the two middle p10s, or the higher one (`upper`).
MEDIAN_METHODS = {False: "linear", True: "higher"}
LEVEL_EPS = 1e-9
SILENCE = "silence"


def programme_windows(windows, routes):
    """The windows not routed as silence, or every window when all of them are."""
    kept = [window for window, route in zip(windows, routes) if route != SILENCE]
    return kept or list(windows)


def live_levels_db(mono, rate):
    """The 20 ms frame levels in dB within R1's 90 dB of the loudest one: digital silence and padding are no mute."""
    levels = 20.0 * np.log10(dsp_metrics.frame_levels(mono, max(1, int(MUTE_FRAME_S * rate))) + LEVEL_EPS)
    return levels[levels > levels.max() - balance_metrics.DYNAMIC_RANGE_DB] if levels.size else levels


def quiet_level_db(mono, rate):
    """The p10 of `live_levels_db`, or None when no frame is live."""
    levels = live_levels_db(mono, rate)
    return float(np.percentile(levels, MUTE_FLOOR_PERCENTILE)) if levels.size else None


def _window_floors(source, rate, windows):
    floors = [quiet_level_db(source[window.slice_of(rate)], rate) for window in windows]
    return [floor for floor in floors if floor is not None]


def median_floor_db(source, rate, windows, upper=False):
    """The median over `windows` of each one's p10 (`quiet_level_db`), None when none has a live frame."""
    floors = _window_floors(source, rate, windows)
    return float(np.percentile(floors, 50, method=MEDIAN_METHODS[bool(upper)])) if floors else None


def _window_span(length, rate, window):
    sl = window.slice_of(rate)
    start, stop = max(0, sl.start), min(length, sl.stop)
    return (start, stop) if stop > start else None


def _nonempty_spans(length, rate, windows):
    raw = [_window_span(length, rate, window) for window in windows]
    return sorted(span for span in raw if span is not None)


def _add_span(spans, start, stop):
    if spans and start <= spans[-1][1]:
        spans[-1] = (spans[-1][0], max(spans[-1][1], stop))
    else:
        spans.append((start, stop))


def _covered_spans(length, rate, windows):
    """Merged `[start, stop)` sample spans covered by `windows` inside `[0, length)`."""
    spans = []
    for start, stop in _nonempty_spans(length, rate, windows):
        _add_span(spans, start, stop)
    return spans


def span_floor_db(source, rate, windows):
    """The p25 of the live 20 ms levels over the source samples `windows` cover (each sample once), None with none."""
    spans = _covered_spans(len(source), rate, windows)
    if not spans:
        return None
    samples = np.concatenate([source[start:stop] for start, stop in spans])
    levels = live_levels_db(samples, rate)
    return float(np.percentile(levels, MUTE_SPAN_PERCENTILE)) if levels.size else None


def _higher(*floors):
    """The highest of the floors that were read, None when none was."""
    read = [floor for floor in floors if floor is not None]
    return max(read) if read else None


def mute_floor_db(source, rate, windows, routes):
    """The source's floor, from the programme windows' 20 ms levels; None with no live frame."""
    kept = programme_windows(windows, routes)
    if len(kept) >= MUTE_MEDIAN_WINDOWS:
        return median_floor_db(source, rate, kept)
    return _higher(median_floor_db(source, rate, kept, upper=True), span_floor_db(source, rate, kept))


def source_mute_floor_db(source, rate, window_s=15.0, hop_s=7.5):
    """`mute_floor_db` on `source` using its standard windows and routes."""
    windows = audio_io.windows(len(source), rate, window_s, hop_s)
    routes = [audio_io.route_window(source[window.slice_of(rate)], rate) for window in windows]
    return mute_floor_db(source, rate, windows, routes)


def holds_mute(mono, rate, floor_db):
    """Whether a source window holds an analog mute: 5 % of its live 20 ms frames 15 dB or more under `floor_db`."""
    if floor_db is None:
        return False
    levels = live_levels_db(mono, rate)
    return bool(levels.size) and float(np.mean(levels <= floor_db - MUTE_MARGIN_DB)) >= MUTE_MAX_SHARE
