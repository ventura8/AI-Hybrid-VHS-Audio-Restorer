"""Breathing read where the programme cannot reach, for the defect map (`defect_pump_fullband`, off).

`modules/defect_pump.py` reads the floor in the band its loud frames reach least, up to 16 kHz. On speech whose own
band reaches 11 kHz over a tape noise that is 30-50 dB down above 13-15 kHz, that band still holds the programme or no
hiss at all, and the reader found 3 of 30 audibly breathing fixtures (`breathing_v2`); no reader tried on them reached
9 (`docs/configuration.md`, the pump paragraphs of "The Defect Map"). A Hi-Fi track's hiss reaches 20 kHz, and there
the breathing stands alone: this reader takes the band `FREE_HZ` (14-20 kHz) and the programme band `PROGRAMME_HZ`
(200 Hz-10 kHz), each the power mean of its sub-bands' dB levels smoothed over `SMOOTH_FRAMES`.

- the floor: the free band over its minimum statistics, the least of its `FLOOR_MEAN_FRAMES` mean over
  `FLOOR_MIN_FRAMES` (3 s), so a slow wander of the tape's floor is not read as a breath;
- the envelope: the programme band through a peak follower that falls `RELEASE_DB_PER_FRAME`, the lagged programme a
  breathing floor follows after each word;
- the window breathes when the free band's median over the loud frames (the envelope `LOUD_DB` over its
  `FLOOR_PERCENTILE`) stands `LIFT_DB` over its median in the pauses (within `QUIET_DB`), correlates with the envelope
  at `MIN_CORRELATION` or more, follows it at a slope within `SLOPE_RANGE` over the active frames (a compander's
  half-law, smoothed by the release; programme in the band reads about 1) and its loud frames' 10-90% spread stays
  within `SPREAD_DB` (programme in the band scatters it wider).

Recall and false alarms (`docs/configuration.md`): 26 of 30 `breathing_v2_fullband` fixtures (seed 4242), 28 of 30 on
a held-out draw (seed 5151), none of realistic-v2's 455 non-pump fixtures, 1 of the 235 IA hunt excerpts.
"""

import numpy as np
from scipy.ndimage import minimum_filter1d, uniform_filter1d

from modules.defect_impulses import make_event
from modules.defect_pump import loud_runs

FRAME_S = 0.01
FFT_SIZE = 2048
PROGRAMME_HZ = (200.0, 1000.0, 2000.0, 4000.0, 8000.0, 10000.0)
FREE_HZ = (14000.0, 16000.0, 18000.0, 20000.0)
MAX_SHARE_OF_RATE = 0.49
SMOOTH_FRAMES = 5
FLOOR_MEAN_FRAMES = 50
FLOOR_MIN_FRAMES = 300
RELEASE_DB_PER_FRAME = 8.7 / 30.0
FLOOR_PERCENTILE = 10.0
QUIET_DB = 3.0
LOUD_DB = 10.0
MIN_FRAMES = 20
LIFT_DB = (2.0, 8.0)
MIN_CORRELATION = 0.35
SLOPE_RANGE = (0.15, 0.6)
SPREAD_DB = 10.0
RECOVERY_S = 0.3


def _band_db(power, freqs, edges):
    """Per frame the power mean of the sub-bands' dB levels, each smoothed over `SMOOTH_FRAMES`."""
    columns = [10.0 * np.log10(power[:, (freqs >= lo) & (freqs < hi)].mean(axis=1) + 1e-30) for lo, hi in zip(edges[:-1], edges[1:])]
    smoothed = uniform_filter1d(np.stack(columns, axis=1), SMOOTH_FRAMES, axis=0)
    return 10.0 * np.log10(np.mean(10.0 ** (smoothed / 10.0), axis=1) + 1e-30)


def levels_db(mono, rate):
    """`(programme, free band)` levels in dB per `FRAME_S` frame, and the hop in samples."""
    hop = max(1, int(FRAME_S * rate))
    data = np.asarray(mono, dtype=np.float64)
    count = max(0, (len(data) - FFT_SIZE) // hop + 1)
    index = np.arange(FFT_SIZE)[None, :] + hop * np.arange(count)[:, None]
    power = np.abs(np.fft.rfft(data[index] * np.hanning(FFT_SIZE), axis=1)) ** 2
    freqs = np.fft.rfftfreq(FFT_SIZE, 1.0 / rate)
    return _band_db(power, freqs, PROGRAMME_HZ), _band_db(power, freqs, FREE_HZ), hop


def envelope_db(programme):
    """The programme's peak follower: each frame the greater of the level and the last value less the release."""
    out = np.empty_like(programme)
    held = programme[0]
    for index, level in enumerate(programme):
        held = max(level, held - RELEASE_DB_PER_FRAME)
        out[index] = held
    return out


def frame_classes(envelope):
    """`(quiet, loud, active)` frame masks of the envelope over its `FLOOR_PERCENTILE`."""
    floor = float(np.percentile(envelope, FLOOR_PERCENTILE))
    return envelope <= floor + QUIET_DB, envelope >= floor + LOUD_DB, envelope >= floor + QUIET_DB


def over_floor(free):
    """The free band over its minimum statistics."""
    return free - minimum_filter1d(uniform_filter1d(free, FLOOR_MEAN_FRAMES), FLOOR_MIN_FRAMES)


def reading(programme, free):
    """The window's `{lift, correlation, slope, spread}`, or None with too few pause, loud or active frames or a flat band."""
    envelope = envelope_db(programme)
    quiet, loud, active = frame_classes(envelope)
    relative = over_floor(free)
    if min(int(quiet.sum()), int(loud.sum()), int(active.sum())) < MIN_FRAMES or np.std(relative) <= 0.0:
        return None
    return {
        "lift": float(np.median(relative[loud]) - np.median(relative[quiet])),
        "correlation": float(np.corrcoef(relative, envelope)[0, 1]),
        "slope": float(np.polyfit(envelope[active], relative[active], 1)[0]),
        "spread": float(np.percentile(relative[loud], 90) - np.percentile(relative[loud], 10)),
    }


def breathes(found):
    """Whether a reading lifts within `LIFT_DB`, correlates, follows the half-law and moves as a block."""
    if found is None:
        return False
    lifted = LIFT_DB[0] <= found["lift"] <= LIFT_DB[1] and found["correlation"] >= MIN_CORRELATION
    return lifted and SLOPE_RANGE[0] <= found["slope"] <= SLOPE_RANGE[1] and found["spread"] <= SPREAD_DB


def _readable(mono, rate):
    """Whether the buffer holds four FFT frames and the rate reaches the free band's top."""
    return len(mono) >= 4 * FFT_SIZE and MAX_SHARE_OF_RATE * rate >= FREE_HZ[-1]


def _event(release, found, rate, total):
    """The pump event from the sample `release` to `RECOVERY_S` after it, its end clamped to `total` when given."""
    meta = {
        "direction": "swell",
        "reader": "fullband",
        "duration_ms": round(1000.0 * RECOVERY_S, 1),
        "band_hz": [FREE_HZ[0], FREE_HZ[-1]],
        "spread_db": round(found["spread"], 2),
        "slope": round(found["slope"], 3),
        "correlation": round(found["correlation"], 3),
    }
    stop = release + int(RECOVERY_S * rate)
    return make_event("pump", release, stop if total is None else min(stop, total), None, found["lift"], meta)


def pump_events(mono, rate, offset, core, total=None):
    """The breathing events of a mono buffer (absolute sample `offset`) whose loud passage ends inside `core`."""
    if not _readable(mono, rate):
        return []
    programme, free, hop = levels_db(mono, rate)
    found = reading(programme, free)
    if not breathes(found):
        return []
    releases = _releases(programme, hop, offset)
    return [_event(release, found, rate, total) for release in releases if core[0] <= release < core[1]]


def _releases(programme, hop, offset):
    """The absolute sample at which each loud passage ends; a passage still loud on the buffer's last frame yields none."""
    loud = frame_classes(envelope_db(programme))[1]
    return [offset + hi * hop + FFT_SIZE // 2 for _lo, hi in loud_runs(loud) if hi < len(loud)]
