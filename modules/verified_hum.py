"""Hum repair for verified repair: f0 tracked, each audible harmonic fitted, the estimate ramped.

The tracked subtractor (`modules/hum_subtract.py`) left mapped hum audible on short clips: a
span whose quiet frames did not show the series fell through to edge runs, and a tape with no
other hum span subtracted none of them. This estimator follows the plan the overnight task
named: track f0, fit amplitude and phase per harmonic by least squares on 150 ms frames, keep
every harmonic that is audible at the listener's level, and ramp the estimate at the span.
"""

import numpy as np

from modules import defect_span_apply, hum_subtract
from modules.ear import iso226

FRAME_S = 0.15
TRACK_PASSES = 8
MAX_HARMONICS = 16
AUDIBLE_MARGIN_DB = 0.0
ISO_HZ = (20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0)
ISO_DB = (78.5, 68.7, 59.5, 51.1, 44.0, 37.5, 31.5, 26.5, 22.1, 17.9, 14.4, 11.4, 8.4, 6.2, 4.4, 3.0, 2.2)


def repair_span(audio, event, rate):
    """`audio` with `event`'s hum subtracted on its channels; `audio` itself when nothing stands."""
    start, stop = int(event["start"]), int(event["end"])
    if stop - start < int(round(FRAME_S * rate)):
        return audio
    out = np.array(audio, dtype=np.float32, copy=True)
    changed = _repair_channels(out, event, rate, start, stop)
    return out if changed else audio


def _repair_channels(out, event, rate, start, stop):
    """Subtract the fitted hum on each of `event`'s channels; True when any channel changed."""
    changed = False
    for channel in _channels(event, out.shape[1]):
        if _repair_channel(out, channel, rate, start, stop, _nominal(event)):
            changed = True
    return changed


def _repair_channel(out, channel, rate, start, stop, nominal):
    """Subtract the span's hum on one channel; True when an estimate stood."""
    planned = plan_audible(out[start:stop, channel], rate, nominal)
    if planned is None:
        return False
    estimate = _fit(out[start:stop, channel], rate, *planned)
    ramp = defect_span_apply.edge_ramp(stop - start, rate)
    repaired = out[start:stop, channel] - estimate * ramp
    repaired = _subtract_leftover(repaired, rate, planned, ramp)
    out[start:stop, channel] = np.asarray(repaired, dtype=np.float32)
    return True


def _subtract_leftover(repaired, rate, planned, ramp):
    """`repaired` with a second fit of the original audible harmonics, when any still stand."""
    leftover = _leftover_estimate(repaired, rate, planned)
    return repaired if leftover is None else repaired - leftover * ramp


def _leftover_estimate(repaired, rate, planned):
    """A fit of `planned`'s harmonics that are still audible, or None."""
    f0, harmonics = planned
    kept = np.intersect1d(harmonics, audible_harmonics(repaired, rate, f0))
    return None if kept.size == 0 else _fit(repaired, rate, f0, kept)


def estimate_channel(signal, rate, nominal=None):
    """The ramped-ready hum estimate of one channel's span, or None when no audible series stands."""
    signal = np.asarray(signal, dtype=np.float64)
    planned = plan_audible(signal, rate, nominal)
    if planned is None:
        return None
    return _fit(signal, rate, *planned)


def plan_audible(signal, rate, nominal=None):
    """`(f0, harmonics)` of every audible mains harmonic, or None when the fundamental is silent."""
    planned = hum_subtract.plan(signal, rate, nominal)
    f0 = planned[0] if planned is not None else _fallback_f0(signal, rate, nominal)
    if f0 is None:
        return None
    harmonics = audible_harmonics(signal, rate, f0)
    return (f0, harmonics) if len(harmonics) else None


def audible_harmonics(signal, rate, f0):
    """Harmonic numbers of `f0` that stand as a mains line and are audible at the listener's level."""
    series = _series_harmonics(signal, rate, f0)
    kept = [k for k in series if _audible_line(signal, rate, k * f0)]
    return np.asarray(kept, dtype=np.float64)


def _series_harmonics(signal, rate, f0):
    """Harmonics of `f0` that stand `LINE_MIN_EXCESS_DB` over their neighbourhood."""
    found = set()
    for reader in (hum_subtract.spectrum, hum_subtract.block_spectrum):
        freqs, psd = reader(signal, rate)
        found.update(harmonic for harmonic, _peak in hum_subtract.gate(freqs, psd, f0, rate))
    return sorted(found)


def _fit(signal, rate, f0, harmonics):
    """Least-squares amplitude and phase per harmonic on tracked 150 ms frames."""
    frame = int(min(len(signal), round(FRAME_S * rate)))
    hop = max(1, frame // 2)
    starts = hum_subtract.frame_starts(len(signal), frame, hop)
    hops = np.diff(starts)
    offsets = np.zeros(len(starts))
    phase = hum_subtract.tracked_phase(f0, offsets, starts, frame, len(signal), rate)
    for _ in range(TRACK_PASSES):
        fitted = hum_subtract.fit_frames(signal, phase, harmonics, starts, frame)
        offsets = offsets + hum_subtract.drift_hz(fitted, harmonics, hops, rate)
        phase = hum_subtract.tracked_phase(f0, offsets, starts, frame, len(signal), rate)
    coefficients = hum_subtract.steady(hum_subtract.fit_frames(signal, phase, harmonics, starts, frame))
    return hum_subtract.resynthesise(coefficients, phase, harmonics, starts, frame)


def _audible_line(signal, rate, hz):
    """Whether the gated line at `hz` clears ISO 226 at the listener's playback level."""
    if hz >= 0.5 * rate - 1.0:
        return False
    level = _line_dbfs(signal, rate, hz)
    offset = iso226.spl_offset_db(signal)
    return bool(level + offset - _iso_db(hz) >= AUDIBLE_MARGIN_DB)


def _iso_db(hz):
    """ISO 226:2003 at `hz`, interpolated through 800 Hz rather than clamped at 250 Hz."""
    freq = float(np.clip(hz, ISO_HZ[0], ISO_HZ[-1]))
    return float(np.interp(np.log(freq), np.log(ISO_HZ), ISO_DB))


def _line_dbfs(signal, rate, hz):
    """The Hann-windowed amplitude at `hz`, in dB re full scale."""
    window = np.hanning(len(signal))
    spec = np.fft.rfft(signal * window)
    freqs = np.fft.rfftfreq(len(signal), 1.0 / rate)
    index = int(np.argmin(np.abs(freqs - hz)))
    amp = 2.0 * np.abs(spec[index]) / max(float(np.sum(window)), 1e-12)
    return float(20.0 * np.log10(max(amp, 1e-12)))


def _fallback_f0(signal, rate, nominal):
    """The nominal or voted mains fundamental when `plan` found no gated series."""
    if nominal:
        return float(nominal)
    return hum_subtract.family(*hum_subtract.spectrum(signal, rate), rate, None)


def _nominal(event):
    """The event's own fundamental, or None."""
    meta = event.get("meta") if isinstance(event.get("meta"), dict) else {}
    for key in ("f0_hz", "mains_hz"):
        if meta.get(key):
            return float(meta[key])
    return None


def _channels(event, count):
    """The channels `event` covers."""
    channel = event.get("channel")
    if isinstance(channel, int) and not isinstance(channel, bool) and 0 <= channel < count:
        return [channel]
    return list(range(count))
