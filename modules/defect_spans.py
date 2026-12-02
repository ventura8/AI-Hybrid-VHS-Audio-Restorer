"""Hum, CRT whistle, buzz and wow for the defect map (`modules/defect_map.py`), read per `SPAN_S` span of the mono mix.

- hum: pass 1's reading (`vhs_analysis`: `hum_excess_db` of the span's quieter half, the family that reads higher),
  taken from pass 1's rows when they are given; present from `HUM_PRESENT_DB`, its severity the excess in dB;
- whistle: the ear's `dsp_metrics.whistle_line_db` at either video line rate (PAL 15625 Hz, NTSC 15734 Hz), present
  from `WHISTLE_PRESENT_DB` (pass 1's whistle unit, `vhs_segments.UNITS`);
- buzz: the comb past hum's eight harmonics on the video field rate (`defect_impulses.FIELD_RATES_HZ`, 50 and
  59.94 Hz): a Hi-Fi head switch bursts once per field, so its fundamental is the field rate and its harmonics run
  to several kHz, and an EMI mains buzz (to the eightieth harmonic) lies within `BUZZ_PEAK_BINS` of that comb up to
  `BUZZ_TOP_HZ`. Each harmonic from the ninth up is read against the valleys midway to its neighbours, summed as
  energy, on the span's quieter half; present from `BUZZ_PRESENT_DB` for `MIN_SPANS` spans;
- wow: the line-rate tone recorded on the tape, tracked per `WOW_FRAME` (`auto_scanner`'s speed reference: the peak
  of the line-rate band, prominent by `DRIFT_REF_PROMINENCE`), its RMS deviation from the span's median in cents;
  present from `WOW_MIN_CENTS`, and read only in a span whose tone stands out as a whistle (a faint or notched tone
  tracks its own noise: 8-13 cents on realistic-v2 fixtures without wow). Programme pitch never moves this reference,
  so music is not read as wow. `WOW_MIN_CENTS` (3 cents, 0.17 %) sits under the linear audio track's own wow and
  flutter (under 0.2 % WRMS at SP, 0.3 % at LP, 0.4 % at SLP in Panasonic's service manual; 0.39 % measured), so
  a reading of 3.5-7 cents is a healthy linear track; the reading is unweighted RMS, not WRMS. On NTSC the
  15734 Hz tone may be the broadcast's MTS stereo pilot rather than the line whine (Pastuszak 2008 tracked the
  pilot); a copy that adds a pilot of its own carries a steady tone that reads no wow, so a tape's wow is read
  only off a tone that moves with it.

Consecutive spans that carry the same defect at the same frequency join into one event whose severity is the largest.
"""

import numpy as np
import scipy.signal

from modules.auto_scanner import DRIFT_REF_PROMINENCE, SPEED_REFERENCE_HZ, _refine_peak_bin
from modules.defect_impulses import FIELD_RATES_HZ, make_event
from modules.ear import dsp_metrics
from modules.ear.hum import HUM_PRESENT_DB, MAINS_CANDIDATES_HZ, hum_excess_db
from modules.vhs_analysis import quiet_half
from modules.vhs_segments import UNITS

SPAN_S = 4.0
WHISTLE_PRESENT_DB = UNITS["whistle_db"]
BUZZ_FIRST_HARMONIC = 9
BUZZ_TOP_HZ = 4000.0
BUZZ_NPERSEG = 8192
BUZZ_PEAK_BINS = 2
BUZZ_VALLEY_HZ = (21.0, 27.0)
BUZZ_PRESENT_DB = 8.0
BUZZ_BASES_HZ = FIELD_RATES_HZ
WOW_FRAME = 8192
WOW_BAND_HZ = (15450.0, 15900.0)
WOW_MIN_SHARE = 0.5
WOW_MIN_CENTS = 3.0
SPAN_KINDS = ("hum", "whistle", "buzz", "wow")


def hum_reading(span, rate):
    """`(excess dB, family Hz)` of the span's quieter half: the family whose harmonics stand higher."""
    quiet = quiet_half(span, rate)
    return max((float(hum_excess_db(quiet, rate, hz)), float(hz)) for hz in MAINS_CANDIDATES_HZ)


def hum_from_analysis(analysis, start, stop):
    """`(excess dB, family Hz)` over pass 1's rows inside `[start, stop)`: their median excess and the commonest family."""
    lo = start // analysis.hop
    hi = max(lo + 1, stop // analysis.hop)
    excess = analysis.rows["hum_db"][lo:hi]
    family = analysis.rows["hum_hz"][lo:hi]
    if not len(excess):
        return 0.0, 0.0
    values, counts = np.unique(family, return_counts=True)
    return float(np.median(excess)), float(values[int(np.argmax(counts))])


def whistle_reading(span, rate):
    """`(excess dB, line Hz)`: the louder of the two line rates' whistles (0 when the span is too short)."""
    readings = [(dsp_metrics.whistle_line_db(span, rate, line) or 0.0, line) for line in SPEED_REFERENCE_HZ if line < rate / 2.0]
    return max(readings) if readings else (0.0, 0.0)


def _comb_excess_db(freqs, psd, base_hz):
    """The comb from `BUZZ_FIRST_HARMONIC` up over the valleys between its harmonics, in dB."""
    step = freqs[1] - freqs[0]
    lo, hi = (int(round(hz / step)) for hz in BUZZ_VALLEY_HZ)
    peaks, valleys = 0.0, 0.0
    for harmonic in range(BUZZ_FIRST_HARMONIC, int(min(BUZZ_TOP_HZ, freqs[-1] - 30.0) // base_hz) + 1):
        centre = int(round(harmonic * base_hz / step))
        peaks += float(np.max(psd[slice(centre - BUZZ_PEAK_BINS, centre + BUZZ_PEAK_BINS + 1)]))
        sides = (psd[slice(centre - hi, centre - lo + 1)], psd[slice(centre + lo, centre + hi + 1)])
        valleys += float(np.mean(np.concatenate(sides)))
    return 10.0 * np.log10((peaks + 1e-30) / (valleys + 1e-30)) if valleys > 0.0 else 0.0


def buzz_reading(span, rate):
    """`(excess dB, field Hz)` of the field-rate comb past the hum's harmonics on the span's quieter half."""
    quiet = np.asarray(quiet_half(span, rate), dtype=np.float64)
    if len(quiet) < BUZZ_NPERSEG:
        return 0.0, 0.0
    freqs, psd = scipy.signal.welch(quiet, rate, nperseg=BUZZ_NPERSEG)
    return max((float(_comb_excess_db(freqs, psd, hz)), float(hz)) for hz in BUZZ_BASES_HZ)


def _whine_track(span, rate):
    """The line whine's frequency per `WOW_FRAME` frame where it stands out, and the share of frames where it does."""
    count = len(span) // WOW_FRAME
    frames = np.asarray(span[: count * WOW_FRAME], dtype=np.float64).reshape(count, WOW_FRAME)
    spectra = np.abs(np.fft.rfft(frames * np.hanning(WOW_FRAME), axis=1))
    width = rate / float(WOW_FRAME)
    band = np.flatnonzero((np.arange(spectra.shape[1]) * width >= WOW_BAND_HZ[0]) & (np.arange(spectra.shape[1]) * width <= WOW_BAND_HZ[1]))
    peaks = band[np.argmax(spectra[:, band], axis=1)]
    prominent = spectra[np.arange(count), peaks] > DRIFT_REF_PROMINENCE * np.median(spectra[:, band], axis=1)
    track = [_refine_peak_bin(spectra[i], peaks[i]) * width for i in np.flatnonzero(prominent)]
    return np.asarray(track), float(np.mean(prominent))


def wow_reading(span, rate):
    """`(RMS drift in cents, mean line Hz)` of the line whine over the span, (0, 0) where no whine can be tracked."""
    if rate / 2.0 <= WOW_BAND_HZ[1] or len(span) < 4 * WOW_FRAME:
        return 0.0, 0.0
    track, share = _whine_track(span, rate)
    if share < WOW_MIN_SHARE or len(track) < 4:
        return 0.0, 0.0
    cents = 1200.0 * np.log2(track / np.median(track))
    return float(np.sqrt(np.mean(cents**2))), float(np.mean(track))


def span_readings(mono, rate, start, analysis=None):
    """Every span kind's `(severity, Hz)` for the span of `mono` that starts at absolute sample `start`."""
    stop = start + len(mono)
    hum = hum_from_analysis(analysis, start, stop) if analysis is not None else hum_reading(mono, rate)
    whistle = whistle_reading(mono, rate)
    # Wow is read only off a whine that stands out as a whistle: a faint or notched one tracks its noise, not the tape.
    wow = wow_reading(mono, rate) if whistle[0] >= WHISTLE_PRESENT_DB else (0.0, 0.0)
    return {"start": start, "stop": stop, "hum": hum, "whistle": whistle, "buzz": buzz_reading(mono, rate), "wow": wow}


THRESHOLDS = {"hum": HUM_PRESENT_DB, "whistle": WHISTLE_PRESENT_DB, "buzz": BUZZ_PRESENT_DB, "wow": WOW_MIN_CENTS}
META_KEY = {"hum": "mains_hz", "whistle": "line_hz", "buzz": "field_hz", "wow": "line_hz"}
MIN_SPANS = {"hum": 2, "buzz": 2}


def _continues(previous, reading, kind):
    """Whether a present span continues the event `previous`: adjacent, and (but for wow's moving tone) the same
    frequency."""
    same_hz = kind == "wow" or previous["meta"][META_KEY[kind]] == float(reading[kind][1])
    return previous["end"] == reading["start"] and same_hz


def _extend(event, reading, kind):
    """`event` grown over one more present span."""
    event["end"] = reading["stop"]
    event["severity"] = max(event["severity"], float(reading[kind][0]))
    event["meta"]["spans"] += 1


def _joined(readings, kind):
    """Consecutive present spans joined into events, severity the largest, each with its span count."""
    events = []
    for reading in (row for row in readings if row[kind][0] >= THRESHOLDS[kind]):
        _join(events, reading, kind)
    return events


def _join(events, reading, kind):
    """Adds one present span to `events`: grown onto the last event it continues, or as a new event."""
    if events and _continues(events[-1], reading, kind):
        _extend(events[-1], reading, kind)
        return
    severity, hz = reading[kind]
    events.append(make_event(kind, reading["start"], reading["stop"], None, severity, {META_KEY[kind]: float(hz), "spans": 1}))


def span_events(readings, kind):
    """The events of one span kind: consecutive present spans joined, severity the largest.

    Hum and the comb buzz must hold for `MIN_SPANS` spans: a mains line is stationary, where a music partial that
    lands on a harmonic for one span is not (on realistic-v2 a single 4 s span read hum on 155 of 355 hum-free
    fixtures, nearly all music).
    """
    return [event for event in _joined(readings, kind) if event["meta"]["spans"] >= MIN_SPANS.get(kind, 1)]
