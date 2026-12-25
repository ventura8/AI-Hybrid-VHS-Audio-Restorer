"""Whether a click of the defect map (`modules/defect_impulses.py`) is audible, read the way ear v4 reads hiss.

The tape is played at ear v4's critical level (`ear.hiss_floor.L_CRIT_DB`: its loud frames at 75 dB SPL, or the
calibrated listener's 86.8). A click's waveform is its AR prediction error over the event; the programme around it
is the buffer with that error taken out. The click is audible when, in some 1-ERB band of some 2048-sample frame
around it, it stands over the programme's masked threshold (`ear.auditory.band_nmr`, the spread excitation 24 dB
down, floored at the listener's threshold in quiet). Its severity stays the AR error over the local spread; the
reading goes into `meta` as `nmr_db` and `audible`, so a repair can leave an inaudible click alone: a programme's
own transient under loud music is masked, a pop in a pause is not.
"""

import numpy as np

from modules.ear import auditory, hiss_floor

HALF_WINDOW = auditory.NMR_FRAME
AUDIBLE_NMR_DB = auditory.AUDIBLE_NMR_DB
POWER_BLOCK = 1024 * auditory.LEVEL_FRAME


def spl_offset_db(loud_power):
    """dB to add to a mean-square dBFS so the tape's loud frames (mean square `loud_power`) play at the critical level."""
    return float(hiss_floor.L_CRIT_DB - 10.0 * np.log10(max(float(loud_power), 1e-20)))


def loud_power(frame_powers):
    """The mean of the 1024-sample frame powers at or over their 70th percentile (`auditory.loud_frame_power`)."""
    power = np.asarray(frame_powers, dtype=np.float64)
    if not len(power):
        return 1e-20
    return float(np.mean(power[power >= np.percentile(power, auditory.LOUD_FRAME_PERCENTILE)])) + 1e-20


def frame_powers(audio):
    """The mean square of each whole 1024-sample frame of `(samples, channels)` audio over every channel."""
    count = len(audio) // auditory.LEVEL_FRAME
    if not count:
        return np.empty(0, dtype=np.float64)
    end = count * auditory.LEVEL_FRAME
    return np.concatenate([_block_powers(audio[slice(start, min(end, start + POWER_BLOCK))]) for start in range(0, end, POWER_BLOCK)])


def _block_powers(block):
    frames = np.asarray(block, dtype=np.float64).reshape(len(block) // auditory.LEVEL_FRAME, -1)
    return np.mean(frames**2, axis=1)


def click_nmr_db(samples, error, span, rate, offset_db):
    """The largest noise-to-mask ratio of the click over buffer indices `span` against the programme around it."""
    lo, hi = span
    start, stop = max(0, lo - HALF_WINDOW), min(len(samples), hi + HALF_WINDOW)
    click = np.zeros(stop - start)
    click[slice(lo - start, hi - start)] = error[slice(lo, hi)]
    reference = np.asarray(samples[slice(start, stop)], dtype=np.float64) - click
    return float(np.max(auditory.band_nmr(reference, click, rate, offset_db)))
