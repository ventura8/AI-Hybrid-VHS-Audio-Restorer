"""Mains hum readings: harmonic excess, line level, low-band deviation and rumble.

Moved from `scripts/measure_hum.py` so the app's two-pass analysis can read them.
"""

import numpy as np
import scipy.signal

from modules.ear.align import _align
from modules.ear.levels import LOUD_PERCENTILE, _frames, _mono

HARMONICS = 8
HUM_BAND_HZ = (50.0, 400.0)
# A tape "carries hum" when its harmonic excess clears this. Set from the distribution over
# the corpus so the subset is the tapes where the defect is plainly present, not marginal.
HUM_PRESENT_DB = 6.0
MAINS_CANDIDATES_HZ = (50.0, 60.0)
# The rumble reading uses the same two-figure shape: energy taken out of the quiet frames
# below the cutoff, against movement of the loud frames in the band speech shares with it.
RUMBLE_CUTOFF_HZ = 100.0


def _mains_by_evidence(signal_data, rate):
    """Whichever of 50 or 60 Hz the recording's harmonics support.

    The region's nominal frequency is the wrong one on 10 of the 48 corpus tapes that carry
    hum; a stage that removes hum at the right frequency there would go unread at the
    region's. This is the rule the mode's own detector uses.
    """
    return max(MAINS_CANDIDATES_HZ, key=lambda hz: hum_excess_db(signal_data, rate, hz))


def _harmonic_peaks_and_floors(signal_data, rate, mains_hz):
    """Summed peak power at the mains harmonics and summed median power of their neighbourhoods, or None when too short."""
    if len(signal_data) < 16384:
        return None
    freqs, psd = scipy.signal.welch(signal_data, rate, nperseg=16384)
    peaks, floors = 0.0, 0.0
    for k in range(1, HARMONICS + 1):
        target = mains_hz * k
        if target >= freqs[-1]:
            break
        index = int(np.argmin(np.abs(freqs - target)))
        width = 30
        left = psd[slice(max(index - width, 0), max(index - 2, 0))]
        right = psd[slice(index + 3, index + 3 + width)]
        floors += float(np.median(np.concatenate((left, right)))) + 1e-20
        peaks += float(np.max(psd[slice(max(index - 1, 0), index + 2)])) + 1e-20
    return peaks, floors


def hum_excess_db(signal_data, rate, mains_hz):
    """How far the mains harmonics stand above their own spectral neighbourhood, in dB.

    A ratio rather than an absolute level, so it reads the same on a quiet tape and a loud
    one: each harmonic's peak against the median of its neighbourhood, summed as energy
    across harmonics. Clean audio sits near 0 dB; a humming tape reads well above it.
    """
    pair = _harmonic_peaks_and_floors(signal_data, rate, mains_hz)
    if pair is None:
        return 0.0
    peaks, floors = pair
    return 10.0 * np.log10(peaks / floors)


def hum_line_level_db(signal_data, rate, mains_hz):
    """The summed peak power at the mains harmonics on its own, in dB.

    The excess reading is blind to a chain that lowers the floor around a line it left
    behind: the line then stands out more although it is no louder. Read on gain-matched
    audio, this is whether the lines themselves got quieter.
    """
    pair = _harmonic_peaks_and_floors(signal_data, rate, mains_hz)
    return None if pair is None else 10.0 * np.log10(pair[0])


LOW_FRAME = 8192


def _speech_band_mask(rate, mains_hz):
    """Bins inside 50-400 Hz that are not a mains harmonic.

    Removing hum necessarily drops energy in the band it occupies, so a plain band-energy
    comparison scored a perfect dehum identically to one that had cut the speech out with
    it. Leaving the harmonic bins out of the measure is what separates the two: only energy
    that was never hum can move this figure.
    """
    freqs = np.fft.rfftfreq(LOW_FRAME, 1.0 / rate)
    mask = (freqs >= HUM_BAND_HZ[0]) & (freqs <= HUM_BAND_HZ[1])
    guard = 2 * (rate / LOW_FRAME)
    for k in range(1, HARMONICS + 1):
        mask &= np.abs(freqs - mains_hz * k) > guard
    return mask


def _low_band_deviation_db(source, restored, rate, mains_hz):
    """Movement of the non-hum speech energy in 50-400 Hz across the loud frames."""
    count = min(len(source), len(restored)) // LOW_FRAME
    if count < 4:
        return None
    src = source[: count * LOW_FRAME].reshape(count, LOW_FRAME)
    rst = restored[: count * LOW_FRAME].reshape(count, LOW_FRAME)
    level = np.sqrt(np.mean(src**2, axis=1))
    loud = level >= np.percentile(level, LOUD_PERCENTILE)
    if not loud.any():
        return None
    mask = _speech_band_mask(rate, mains_hz)
    window = np.hanning(LOW_FRAME)
    src_energy = float(np.sum(np.abs(np.fft.rfft(src[loud] * window, axis=1))[:, mask] ** 2)) + 1e-20
    rst_energy = float(np.sum(np.abs(np.fft.rfft(rst[loud] * window, axis=1))[:, mask] ** 2)) + 1e-20
    return abs(10.0 * np.log10(rst_energy / src_energy))


def _rumble_db(signal_data, rate):
    """Level of the quietest fifth of frames below the rumble cutoff, in dB.

    Quiet frames are where rumble stands alone -- a motor does not stop for a pause -- so a
    drop there is the rumble going, where a drop in loud frames could be the bass of the
    programme.
    """
    frames = _frames(signal_data)
    if frames is None or len(frames) < 8:
        return None
    level = np.sqrt(np.mean(frames**2, axis=1))
    quiet = frames[level <= np.percentile(level, 100.0 - LOUD_PERCENTILE)]
    spectrum = np.abs(np.fft.rfft(quiet * np.hanning(frames.shape[1]), axis=1)) ** 2
    freqs = np.fft.rfftfreq(frames.shape[1], 1.0 / rate)
    return float(10.0 * np.log10(np.mean(spectrum[:, freqs <= RUMBLE_CUTOFF_HZ]) + 1e-20))


def _gain_matched(source, restored):
    """The restored signal scaled to the source's level on the loud frames, or None when too short."""
    source_frames, restored_frames = _frames(source), _frames(restored)
    if source_frames is None or restored_frames is None or len(source_frames) < 8:
        return None
    count = min(len(source_frames), len(restored_frames))
    level = np.sqrt(np.mean(source_frames[:count] ** 2, axis=1))
    loud = level >= np.percentile(level, LOUD_PERCENTILE)
    if not loud.any():
        return None
    gain = (float(np.sqrt(np.mean(source_frames[:count][loud] ** 2))) + 1e-12) / (
        float(np.sqrt(np.mean(restored_frames[:count][loud] ** 2))) + 1e-12
    )
    return restored * gain


def measure(source_path, restored_path, mains_hz, band="hum"):
    """Returns the defect removed and the non-defect low-band deviation, both in dB.

    `band` selects the reading: "hum" is the harmonic excess at the mains series, "rumble"
    the level below the cutoff in the quiet frames. The deviation figure is the same for
    both: movement of the loud frames' speech energy in 50-400 Hz, harmonics excluded.
    """
    source, rate = _mono(source_path)
    restored, _rate = _mono(restored_path)
    source, restored, _lag = _align(source, restored, rate)
    restored = _gain_matched(source, restored)
    if restored is None:
        return None
    reader = _band_reader(band)
    before, after = reader(source, rate, mains_hz), reader(restored, rate, mains_hz)
    deviation = _low_band_deviation_db(source, restored, rate, mains_hz)
    if _any_missing(deviation, before, after):
        return None
    row = {
        "hum_excess_source_db": round(float(before), 3),
        "hum_removed_db": round(float(before - after), 3),
        "low_band_deviation_db": round(float(deviation), 3),
    }
    if band == "hum":
        row["hum_line_drop_db"] = _line_drop_db(source, restored, rate, mains_hz)
    return row


def _band_reader(band):
    """The defect reading for `band`: the hum excess, or the quiet frames' rumble level."""
    return hum_excess_db if band == "hum" else lambda data, r, _hz: _rumble_db(data, r)


def _any_missing(*values):
    """True when any reading is None."""
    return any(value is None for value in values)


def _line_drop_db(source, restored, rate, mains_hz):
    """The drop of the mains lines' level from source to restored, or None when either cannot be read."""
    levels = hum_line_level_db(source, rate, mains_hz), hum_line_level_db(restored, rate, mains_hz)
    return None if None in levels else round(float(levels[0] - levels[1]), 3)
