"""AGC and compander pumping for the defect map (`modules/defect_map.py`), read on the mono mix.

A Hi-Fi deck's noise reduction is a 2:1 compander (IEC 60774-2: peak detection, attack 3-10 ms, recovery 70 ms); a
mistracking one leaves the tape's noise floor riding the programme: the hiss rises under each loud passage, at half its
level in dB, and falls back after it with the expander's recovery. An AGC does the opposite: it pulls the floor down
under a loud passage and lets it recover slowly.

The floor is read where the programme does not reach. The window's spectrum is split into `BANDS` log-spaced bands
from `BAND_HZ[0]` to `BAND_HZ[1]` (or 0.45 of the rate); the lowest `PROGRAMME_BANDS` (200 Hz to 1.8 kHz) carry the
programme's level. Each band is read over its own floor, its median over the pause frames (the programme band within
`QUIET_DB` of its `FLOOR_PERCENTILE`). Of the bands above the programme bands, the free band is the one whose median
over the loud frames (`LOUD_DB` over the programme's floor) stands nearest its floor: the programme reaches it least,
so what moves there under the programme is the tape's floor. The window pumps when all three hold:

- the lift: the free band's median over the loud frames stands `LIFT_DB` or more off its pause median, up (a swell)
  or down (a dip);
- the block: the free band's interquartile range over the loud frames stays within `SPREAD_DB`, the floor moved as a
  whole; programme reaching the band (a fricative, a cymbal, full-band music) scatters it far wider;
- the law: the free band follows the programme band at a slope (dB per dB, over the loud and pause frames) within
  `SLOPE_RANGE` in the lift's direction; a 2:1 compander's floor follows at about 0.2-0.4 once the frames are
  smoothed, programme content at about 1, and a floor that wobbles on its own at about 0.

A pumping window maps one event per loud passage (`LOUD_DB` runs of `MIN_LOUD_S` or more, bridged over gaps under
`BRIDGE_S`) that ends inside the core: from its release to `RECOVERY_S` after it, where the floor recovers. Its
severity is the window's lift in dB; `meta` carries the direction (`swell` or `dip`), the length, the free band, its
spread and its slope. Recall and false alarms: `docs/configuration.md`, the pump paragraphs of "The Defect Map".
"""

import numpy as np

from modules.defect_impulses import make_event, true_runs

FRAME_S = 0.01
FFT_SIZE = 2048
BAND_HZ = (200.0, 16000.0)
BANDS = 16
PROGRAMME_BANDS = 8
SMOOTH_FRAMES = 5
FLOOR_PERCENTILE = 10.0
QUIET_DB = 3.0
LOUD_DB = 10.0
MIN_FRAMES = 20
LIFT_DB = 2.0
SPREAD_DB = 2.5
SLOPE_RANGE = (0.15, 0.6)
DIP_SLOPE_RANGE = (0.05, 0.6)
MIN_LOUD_S = 0.05
BRIDGE_S = 0.1
RECOVERY_S = 0.3
MIN_TOP_HZ = 4000.0
FFT_BATCH = 64


def _edges(rate):
    """The `BANDS + 1` band edges in Hz the rate holds."""
    return np.geomspace(BAND_HZ[0], min(BAND_HZ[1], 0.45 * rate), BANDS + 1)


def band_levels_db(mono, rate):
    """Per `FRAME_S` frame the level in dB of each of the `BANDS` bands (smoothed over `SMOOTH_FRAMES`), and the hop."""
    hop = max(1, int(FRAME_S * rate))
    data = np.asarray(mono, dtype=np.float64)
    frames = np.lib.stride_tricks.sliding_window_view(data, FFT_SIZE)[::hop]
    bands = np.empty((len(frames), BANDS))
    freqs = np.fft.rfftfreq(FFT_SIZE, 1.0 / rate)
    edges = _edges(rate)
    masks = [(freqs >= lo) & (freqs < hi) for lo, hi in zip(edges[:-1], edges[1:])]
    window = np.hanning(FFT_SIZE)
    for start in range(0, len(frames), FFT_BATCH):
        batch = slice(start, start + FFT_BATCH)
        power = np.abs(np.fft.rfft(frames[batch] * window, axis=1)) ** 2
        bands[batch] = np.stack([power[:, mask].mean(axis=1) for mask in masks], axis=1)
    kernel = np.ones(SMOOTH_FRAMES) / SMOOTH_FRAMES
    smoothed = np.stack([np.convolve(column, kernel, mode="same") for column in bands.T], axis=1)
    return 10.0 * np.log10(smoothed + 1e-30), hop


def programme_db(levels):
    """The programme bands' level per frame, in dB."""
    return 10.0 * np.log10(np.mean(10.0 ** (levels[:, :PROGRAMME_BANDS] / 10.0), axis=1))


def frame_classes(programme):
    """`(quiet, loud)` frame masks: the programme within `QUIET_DB` of its `FLOOR_PERCENTILE`, or `LOUD_DB` over it."""
    floor = float(np.percentile(programme, FLOOR_PERCENTILE))
    return programme <= floor + QUIET_DB, programme >= floor + LOUD_DB


def reading(levels):
    """The window's pump reading `{lift, spread, slope, band}`, or None when it holds too few pause or loud frames."""
    programme = programme_db(levels)
    quiet, loud = frame_classes(programme)
    if min(int(quiet.sum()), int(loud.sum())) < MIN_FRAMES:
        return None
    excess = levels - np.median(levels[quiet], axis=0)
    upper = np.median(excess[loud, PROGRAMME_BANDS:], axis=0)
    band = PROGRAMME_BANDS + int(np.argmin(np.abs(upper)))
    q75, q25 = np.percentile(excess[loud, band], [75, 25])
    both = quiet | loud
    slope = float(np.polyfit(programme[both], excess[both, band], 1)[0])
    return {"lift": float(upper[band - PROGRAMME_BANDS]), "spread": float(q75 - q25), "slope": slope, "band": band}


def _moved_as_a_block(found):
    """Whether the free band stood `LIFT_DB` off its floor and within `SPREAD_DB` through the loud frames."""
    return found is not None and abs(found["lift"]) >= LIFT_DB and found["spread"] <= SPREAD_DB


def _on_the_law(sign, slope):
    """Whether the free band followed the programme at a slope within the direction's range."""
    low, high = SLOPE_RANGE if sign > 0 else DIP_SLOPE_RANGE
    return low <= sign * slope <= high


def pumps(found):
    """The direction of a pumping reading (+1 a swell, -1 a dip), or 0."""
    if not _moved_as_a_block(found):
        return 0
    sign = 1 if found["lift"] > 0 else -1
    return sign if _on_the_law(sign, found["slope"]) else 0


def loud_runs(loud):
    """The loud passages `[(lo, hi)]` in frames: runs bridged over gaps under `BRIDGE_S`, `MIN_LOUD_S` or longer."""
    bridge, shortest = int(BRIDGE_S / FRAME_S), int(MIN_LOUD_S / FRAME_S)
    filled = loud.copy()
    for lo, hi in true_runs(~loud):
        filled[lo:hi] |= _inner_gap(lo, hi, len(loud), bridge)
    return [(lo, hi) for lo, hi in true_runs(filled) if hi - lo >= shortest]


def _inner_gap(lo, hi, length, bridge):
    """Whether the gap `[lo, hi)` lies between two loud frames and is shorter than `bridge`."""
    return hi - lo < bridge and 0 < lo and hi < length


def _event(release, found, sign, rate, total=None):
    """The pump event from the sample `release` to `RECOVERY_S` after it, its end clamped to `total` (the file length)."""
    edges = _edges(rate)
    meta = {
        "direction": "swell" if sign > 0 else "dip",
        "duration_ms": round(1000.0 * RECOVERY_S, 1),
        "band_hz": [round(float(edges[found["band"]]), 1), round(float(edges[found["band"] + 1]), 1)],
        "spread_db": round(found["spread"], 2),
        "slope": round(found["slope"], 3),
    }
    stop = release + int(RECOVERY_S * rate)
    return make_event("pump", release, stop if total is None else min(stop, total), None, abs(found["lift"]), meta)


def pump_events(mono, rate, offset, core, total=None):
    """The pump events of a mono buffer (absolute sample `offset`) whose loud passage ends inside `core`, each event's
    end clamped to `total` (the file length) when given.

    The reading is taken over this buffer, the window's core and context, not over the whole file: the same samples
    can read differently in another window.
    """
    if not _readable(mono, rate):
        return []
    levels, hop = band_levels_db(mono, rate)
    found = reading(levels)
    sign = pumps(found)
    releases = _releases(levels, hop, offset) if sign else []
    return [_event(release, found, sign, rate, total) for release in releases if core[0] <= release < core[1]]


def _readable(mono, rate):
    """Whether the buffer holds four FFT frames and the rate a top band edge of `MIN_TOP_HZ` or more."""
    return len(mono) >= 4 * FFT_SIZE and _edges(rate)[-1] >= MIN_TOP_HZ


def _releases(levels, hop, offset):
    """The absolute sample at which each loud passage ends (the centre of its first quiet frame). A passage whose
    first quiet frame is the buffer's last has no frame after it to show a recovery, and yields none."""
    loud = frame_classes(programme_db(levels))[1]
    return [offset + hi * hop + FFT_SIZE // 2 for _lo, hi in loud_runs(loud) if hi < len(loud) - 1]
