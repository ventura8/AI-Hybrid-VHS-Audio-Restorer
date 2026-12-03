"""AGC and compander pumping for the defect map (`modules/defect_map.py`), read on the mono mix.

A Hi-Fi deck's noise reduction is a 2:1 compander (IEC 60774-2: peak detection, attack 3-10 ms, recovery 70 ms); a
mistracking one, or an AGC, leaves the tape's noise floor moving with the programme: after a loud passage stops, the
hiss swells and decays back (the expander's recovery) or dips and recovers slowly (an AGC), over tens to hundreds of
milliseconds of what should be a steady pause.

Per `FRAME_S` frame the level of the hiss band (`HISS_BAND_HZ`) and of the programme band (`PROGRAMME_BAND_HZ`) is
read against each band's floor over the window (`FLOOR_PERCENTILE`). A pump frame is one whose hiss band stands
`PUMP_MIN_DB` or more off its floor while the programme band stands off its own floor by the same amount, within
`SHAPE_TOLERANCE_DB`: the whole noise floor moved, keeping the hiss's spectrum. A reverb tail or a sung note's decay
carries the programme's spectrum, standing far higher over the programme band's floor than over the hiss band's; a
word-final 's' stands over the hiss band alone. Neither is read. A run of `MIN_FRAMES` or more pump frames counts only
when it starts within `RELEASE_S` of the programme band standing `LOUD_DB` over its floor: pumping follows a loud
passage. Its severity is the largest modulation in dB; `meta` carries the direction (`swell` or `dip`), the run's
length and its recovery slope in dB per second.
"""

import numpy as np

from modules.defect_impulses import make_event, true_runs

FRAME_S = 0.01
FFT_SIZE = 2048
HISS_BAND_HZ = (4000.0, 8000.0)
PROGRAMME_BAND_HZ = (200.0, 2000.0)
FLOOR_PERCENTILE = 10.0
QUIET_DB = 10.0
SMOOTH_FRAMES = 3
PUMP_MIN_DB = 4.0
SHAPE_TOLERANCE_DB = 6.0
LOUD_DB = 15.0
RELEASE_S = 0.05
MIN_FRAMES = 5
MIN_FLATNESS = 0.4


def _spectra(mono, rate):
    """The power spectra of `FFT_SIZE` frames every `FRAME_S`, their bin frequencies and the hop."""
    hop = max(1, int(FRAME_S * rate))
    data = np.asarray(mono, dtype=np.float64)
    count = max(0, (len(data) - FFT_SIZE) // hop + 1)
    index = np.arange(FFT_SIZE)[None, :] + hop * np.arange(count)[:, None]
    power = np.abs(np.fft.rfft(data[index] * np.hanning(FFT_SIZE), axis=1)) ** 2
    return power, np.fft.rfftfreq(FFT_SIZE, 1.0 / rate), hop


def band_levels_db(mono, rate):
    """Per `FRAME_S` frame: the hiss and programme band levels in dB (each smoothed over `SMOOTH_FRAMES`), the hiss
    band's spectral flatness, and the hop."""
    power, freqs, hop = _spectra(mono, rate)
    kernel = np.ones(SMOOTH_FRAMES) / SMOOTH_FRAMES
    bands = [power[:, (freqs >= lo) & (freqs < hi)] + 1e-30 for lo, hi in (HISS_BAND_HZ, PROGRAMME_BAND_HZ)]
    levels = [np.convolve(10.0 * np.log10(np.mean(band, axis=1)), kernel, mode="same") for band in bands]
    flatness = np.exp(np.mean(np.log(bands[0]), axis=1)) / np.mean(bands[0], axis=1)
    return {"hiss": levels[0], "programme": levels[1], "flatness": np.convolve(flatness, kernel, mode="same"), "hop": hop}


def excess_db(hiss, programme):
    """Each band's frame levels over its floor: its median over the quiet frames, those whose programme band stands
    within `QUIET_DB` of its `FLOOR_PERCENTILE` (the pauses, wherever the floor rides in them)."""
    quiet = programme <= float(np.percentile(programme, FLOOR_PERCENTILE)) + QUIET_DB
    return hiss - float(np.median(hiss[quiet])), programme - float(np.median(programme[quiet]))


def pump_mask(hiss, programme, flatness):
    """Frames where the noise floor itself moved: the hiss band off its floor and noise-like, the programme band
    under `LOUD_DB` and off its floor by as much."""
    shaped = np.abs(programme - hiss) <= SHAPE_TOLERANCE_DB
    return (np.abs(hiss) >= PUMP_MIN_DB) & shaped & (programme < LOUD_DB) & (flatness >= MIN_FLATNESS)


def _after_release(programme, lo, lookback):
    """Whether the programme band stood `LOUD_DB` over its floor within `lookback` frames before frame `lo`."""
    before = programme[slice(max(0, lo - lookback), lo)]
    return bool(len(before) and np.max(before) >= LOUD_DB)


def _event(hiss, span, hop, rate, offset):
    """The pump event over frames `[lo, hi)`: severity the largest modulation, its direction and recovery slope."""
    lo, hi = span
    run = hiss[lo:hi]
    peak = int(np.argmax(np.abs(run)))
    seconds = (hi - lo) * hop / float(rate)
    slope = abs(float(run[peak] - run[-1])) / max(seconds, FRAME_S)
    meta = {
        "direction": "swell" if run[peak] > 0 else "dip",
        "duration_ms": round(1000.0 * seconds, 1),
        "recovery_db_per_s": round(slope, 1),
    }
    return make_event("pump", offset + lo * hop, offset + hi * hop, None, float(np.abs(run[peak])), meta)


def pump_events(mono, rate, offset, core):
    """The pump events of a mono buffer (absolute sample `offset`) whose start falls inside `core`.

    Each band's floor (`excess_db`) is read over this buffer, the window's core and context, not over the whole file:
    the same samples can read differently in another window.
    """
    if min(len(mono) / FFT_SIZE, rate / 2.0 / HISS_BAND_HZ[1]) <= 1.0:
        return []
    frames = band_levels_db(mono, rate)
    hop = frames["hop"]
    hiss, programme = excess_db(frames["hiss"], frames["programme"])
    runs = _runs(hiss, programme, frames["flatness"])
    return [_event(hiss, run, hop, rate, offset) for run in runs if core[0] <= offset + run[0] * hop < core[1]]


def _runs(hiss, programme, flatness):
    """The runs of `MIN_FRAMES` or more pump frames that start just after a loud passage."""
    lookback = max(1, int(RELEASE_S / FRAME_S))
    runs = [(lo, hi) for lo, hi in true_runs(pump_mask(hiss, programme, flatness)) if hi - lo >= MIN_FRAMES]
    return [(lo, hi) for lo, hi in runs if _after_release(programme, lo, lookback)]
