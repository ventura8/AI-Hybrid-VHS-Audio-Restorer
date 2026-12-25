"""A second confirmation of a scene's wow: the mains hum recorded on the tape (`two_pass_wow_hum_confirm`, off).

`wow_correct.follows_programme` confirms the whine against the programme's held partials, which speech seldom holds:
on synthetic speech (20 s scenes) it accepted 19 of 158 wowed scenes. Speech pitch itself confirms nothing (at most 15
of 158; it glides on its own). A mains hum recorded onto the tape carries the transport's speed the way the whine
does, so where one stands clear of the noise it is a second speed reference:

1. **Track.** Each 50/60 Hz harmonic from the 2nd to the 6th heterodyned to 0 Hz (`wow_correct.to_baseband`),
   low-passed at `HUM_BAND_HZ` and read in `BLOCK_S` blocks against the 8-40 Hz band beside it; the harmonic clear of
   the noise (`CLEAR_SNR_DB`) in the most blocks is kept.
2. **Gate.** Refused unless it is clear in at least `MIN_CLEAR_SHARE` of the blocks (absent or masked hum).
3. **Compare.** Its relative speed and the whine's (low-passed alike), each less its mean and its `TREND_HZ` trend,
   `EDGE_S` trimmed at each edge (without the detrend and trim two steady signals read r 0.98), over the clear blocks:
   accepted when Fisher's z reaches `MIN_Z`, the slope against the whine is within `wow_correct.SLOPE_RANGE` and the
   cross-correlation peaks within `MAX_LAG_S` of zero lag. A steady hum (one leaking in from the capture chain) does
   not follow the whine and is refused. z counts the independent samples from the two series' own autocorrelation
   (Bartlett, Bayley-Hammersley: N / (1 + 2 sum rho_x rho_y)): a hum and a whine that each drift slowly on their own
   share few independent samples, and the fixed 12 a second the first version counted accepted 10 of 200 of them.

The harmonics come from the mains family the whine's line rate allows (`LINE_FAMILY`, as the dehum rule reads it),
the other family only where that one has no hum clear of the noise. Off by default: every output keeps its bytes
until the AI ear confirms it.
"""

import math

import numpy as np
from scipy.signal import butter, sosfiltfilt

from . import config as cfg
from . import wow_correct

MAINS_HZ = (50.0, 60.0)
HARMONICS = (2, 3, 4, 5, 6)
STAGE_HZ = 1000.0
OUT_HZ = 100.0
HUM_BAND_HZ = 6.0
SIDE_BAND_HZ = (8.0, 40.0)
# The side band's power scaled to the hum band's width (the study's 12 / 64).
SIDE_SCALE = 12.0 / 64.0
BLOCK_S = 0.25
CLEAR_SNR_DB = 10.0
MIN_CLEAR_SHARE = 0.5
TREND_HZ = 0.3
EDGE_S = 1.0
# z alone does not refuse a hum and a whine wobbling on their own at rates within 10 %: on 30-60 s scenes they read
# z 3-9. The slope range (`wow_correct.SLOPE_RANGE`) and `MAX_LAG_S` refuse them; never loosen either
# (tests/unit/test_wow_hum_null_guard.py).
MIN_Z = 2.0
# The cross-correlation's peak may sit this far from zero lag (a hum on the tape moves with the whine, not after it).
# With the slope range it is what refuses the near-rate null above: do not widen it.
MAX_LAG_S = 0.02
LAG_SEARCH_S = 0.25
# A whine within this of a line rate fixes the mains family (PAL 15625 Hz: 50 Hz; NTSC 15734 Hz: 60 Hz).
LINE_FAMILY = {15625.0: (50.0,), 15734.0: (60.0,)}
LINE_TOLERANCE_HZ = 30.0


def second_opinion(track, mono, rate, reason):
    """`reason` (the programme check's refusal), or '' when the key is on and the tape's hum confirms the whine."""
    if not reason or not cfg.TWO_PASS_WOW_HUM_CONFIRM:
        return reason
    verdict = hum_refusal(track, mono, rate)
    return f"{reason}; {verdict}" if verdict else ""


def hum_refusal(track, mono, rate):
    """'' when the strongest on-tape hum harmonic moves with the whine, else why not."""
    best = strongest_hum(mono, rate, getattr(track, "centre_hz", 0.0)) or {"share": 0.0}
    if best["share"] < MIN_CLEAR_SHARE:
        return f"no hum clear of the noise ({best['share'] * 100:.0f} % of blocks)"
    z, slope, lag = compare(track, best, rate)
    if not _follows(z, slope, lag):
        return f"the hum at {best['hz']:.0f} Hz does not follow it, z {z:.1f}, slope {slope:.2f}, lag {lag * 1000:.0f} ms"
    return ""


def _follows(z, slope, lag=0.0):
    """Whether `(z, slope, lag)` reads a hum moving with the whine."""
    return z >= MIN_Z and wow_correct.SLOPE_RANGE[0] <= slope <= wow_correct.SLOPE_RANGE[1] and abs(lag) <= MAX_LAG_S


def mains_family(line_hz):
    """The mains frequencies a whine at `line_hz` allows: its standard's, or both when it matches neither."""
    nearest = min(LINE_FAMILY, key=lambda line: abs(line - line_hz))
    return LINE_FAMILY[nearest] if abs(nearest - line_hz) <= LINE_TOLERANCE_HZ else MAINS_HZ


def strongest_hum(mono, rate, line_hz=0.0):
    """The harmonic clear of the noise in the most blocks: `{hz, share, rel, clear, out_rate, step}`, or None when short.

    The line rate's family first; the other only where that one holds no hum clear of the noise."""
    family = mains_family(line_hz)
    best = _strongest_of(mono, rate, family)
    if best is None or best["share"] >= MIN_CLEAR_SHARE:
        return best
    return _most_clear([best, _strongest_of(mono, rate, tuple(hz for hz in MAINS_HZ if hz not in family))])


def _strongest_of(mono, rate, family):
    """The harmonic of `family` clear in the most blocks, or None (short scene or empty family)."""
    return _most_clear([read_harmonic(mono, rate, hz) for hz in _harmonic_hz(family)])


def _most_clear(readings):
    """The reading clear in the most blocks, None ignored (None when none is left)."""
    found = [item for item in readings if item is not None]
    return max(found, key=lambda item: item["share"]) if found else None


def _harmonic_hz(family=MAINS_HZ):
    """The candidate harmonics of `family`, in Hz, ascending."""
    return sorted({mains * harmonic for mains in family for harmonic in HARMONICS})


def read_harmonic(mono, rate, hz):
    """One harmonic's relative speed and clear-block mask at ~`OUT_HZ`, or None when the scene is too short."""
    first = max(1, int(rate // STAGE_HZ))
    stage = rate / first
    second = max(1, int(stage // OUT_HZ))
    out_rate = stage / second
    block = max(1, int(BLOCK_S * out_rate))
    baseband = wow_correct.to_baseband(mono, rate, hz, first)
    narrow = _complex_filter(butter(4, HUM_BAND_HZ, fs=stage, output="sos"), baseband)[::second]
    side = _complex_filter(butter(4, SIDE_BAND_HZ, btype="band", fs=stage, output="sos"), baseband)[::second]
    count = len(narrow) // block * block
    if count < 2 * block:
        return None
    tone = np.abs(narrow[:count].reshape(-1, block).mean(axis=1)) ** 2
    noise = np.mean(np.abs(side[:count]).reshape(-1, block) ** 2, axis=1) * SIDE_SCALE + 1e-30
    clear = 10.0 * np.log10(tone / noise + 1e-30) > CLEAR_SNR_DB
    mask = np.concatenate([np.repeat(clear, block), np.zeros(len(narrow) - count, dtype=bool)])
    rel = np.gradient(np.unwrap(np.angle(narrow))) * out_rate / (2.0 * math.pi * hz)
    return {"hz": hz, "share": float(np.mean(clear)), "rel": rel, "clear": mask, "out_rate": out_rate, "step": first * second}


def _complex_filter(sos, values):
    """`values` filtered with `sos` (zero phase), real and imaginary parts alike."""
    return sosfiltfilt(sos, values.real) + 1j * sosfiltfilt(sos, values.imag)


def compare(track, hum, rate):
    """`(z, slope, lag_s)` of the hum's detrended speed against the whine's over the clear blocks, edges trimmed."""
    whine_rate = rate / track.decimation
    smooth = sosfiltfilt(butter(4, HUM_BAND_HZ, fs=whine_rate, output="sos"), track.speed - 1.0)
    times = np.arange(len(hum["rel"])) * hum["step"] / rate
    whine = np.interp(times, np.arange(len(smooth)) / whine_rate, smooth)
    mask = hum["clear"].copy()
    edge = max(1, int(EDGE_S * hum["out_rate"]))
    mask[:edge] = False
    mask[-edge:] = False
    trend = butter(2, TREND_HZ, btype="high", fs=hum["out_rate"], output="sos")
    a = sosfiltfilt(trend, hum["rel"] - np.mean(hum["rel"])) * mask
    b = sosfiltfilt(trend, whine - np.mean(whine)) * mask
    return _statistics(a, b, hum["out_rate"])


def _statistics(hum, whine, out_rate):
    """`(z, slope, lag_s)` of two series zeroed outside the clear blocks: Fisher's z on the effective sample count."""
    sa, sb, sab = float(np.sum(hum * hum)), float(np.sum(whine * whine)), float(np.sum(hum * whine))
    if sa <= 0 or sb <= 0:
        return 0.0, 0.0, 0.0
    correlation = sab / math.sqrt(sa * sb)
    effective = max(4.0, effective_samples(hum, whine))
    z = math.atanh(max(-0.999, min(0.999, correlation))) * math.sqrt(effective - 3.0)
    return z, sab / sb, peak_lag(hum, whine, out_rate)


def _correlations(a, b):
    """The biased cross-correlation of `a` and `b` at lags 0..n-1 then -(n-1)..-1 (FFT, zero padded)."""
    size = 1 << int(math.ceil(math.log2(2 * len(a))))
    return np.fft.irfft(np.fft.rfft(a, size) * np.conj(np.fft.rfft(b, size)), size)


def effective_samples(hum, whine):
    """Bartlett / Bayley-Hammersley: the non-zero samples over (1 + 2 sum over lags of rho_hum(k) rho_whine(k))."""
    count = float(np.count_nonzero(hum))
    auto_a, auto_b = _correlations(hum, hum), _correlations(whine, whine)
    lags = len(hum) // 2
    shared = float(np.sum(auto_a[1:lags] * auto_b[1:lags])) / float(auto_a[0] * auto_b[0])
    return count / max(1.0, 1.0 + 2.0 * shared)


def peak_lag(hum, whine, out_rate):
    """The lag, in seconds, of the cross-correlation's peak within `LAG_SEARCH_S` (parabolic; positive: hum later)."""
    cross = _correlations(hum, whine)
    reach = max(2, int(LAG_SEARCH_S * out_rate))
    window = np.concatenate([cross[-reach:], cross[: reach + 1]])
    peak = int(np.clip(np.argmax(window), 1, len(window) - 2))
    left, centre, right = window[[peak - 1, peak, peak + 1]]
    bend = left - 2.0 * centre + right
    offset = 0.5 * (left - right) / bend if bend < 0 else 0.0
    return (peak - reach + offset) / out_rate
