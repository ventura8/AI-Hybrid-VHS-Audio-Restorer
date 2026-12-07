"""Mains hum subtraction inside the defect map's hum spans: the drifting fundamental tracked, each harmonic fitted.

A notch cuts its band whether or not hum is in it; this estimates the hum and subtracts only that. Per channel and
per span:

1. The family. The event's own fundamental (`meta["f0_hz"]` or `meta["mains_hz"]`), else the scanner's mains report,
   else the one of 50 and 60 Hz whose harmonics stand further over their neighbourhood in the span's spectrum.
2. The harmonics. Up to `MAX_HARMONICS` below Nyquist, each kept only where its line is a peak standing
   `LINE_MIN_EXCESS_DB` over its neighbourhood, so a harmonic that is not there is never fitted to the programme. A
   series without its fundamental is not hum (a held note can sit on one harmonic, as 659 Hz sits on 11 x 60).
3. The fundamental, refined on the kept lines' peaks, then tracked: the harmonics are fitted on 150 ms frames
   overlapping by half against a steady reference, and the turn of the low harmonics' phase from frame to frame is
   the drift (mains wanders, and the transport's wow moves it further).
4. The fit. Against the tracked phase each frame's harmonics are fitted by least squares (amplitude and phase per
   harmonic), resynthesised, overlap-added with a Hann window, and subtracted.
5. The note guard (`quiet_caps`). Each harmonic's amplitude is held to the hum the span carries where programme is
   absent: its level in the frames within `QUIET_SPREAD_DB` of the span's quiet floor, plus `QUIET_MARGIN_DB`. A
   harmonic that stands no line in those frames is not subtracted. Without it a note held 1 s or longer on a line
   (150 Hz is 3 x 50) passed the gate and the running median, and lost about 90% of itself; a hum-free programme
   with a 50 Hz and a 150 Hz part was subtracted whole.

Overlapping hum spans are joined before the fit (`merged`), so every estimate reads the unpatched input. The estimate
is ramped in and out at the span's edges (`defect_span_apply.edge_ramp`), and nothing outside a span moves.
Key `two_pass_hum_subtract`, off until the AI ear confirms it. The speed should be corrected first, so the harmonics
stay narrow; this tracks what drift is left.
"""

from pathlib import Path

import numpy as np
import scipy.ndimage
import scipy.signal

from . import defect_span_apply
from .config import TWO_PASS_HUM_SUBTRACT
from .hum_cancel import _scanner_notch_hz
from .memory_guard import reraise_unrecoverable
from .stage_names import stage_output
from .utils import log_msg

MAINS_HZ = (50.0, 60.0)
MAX_HARMONICS = 16
# A harmonic is fitted only when its line stands this far over its neighbourhood in the span's spectrum.
LINE_MIN_EXCESS_DB = 6.0
# The span's spectrum: transforms up to this long (1.35 Hz bins at 44.1 kHz), and the percentile over them.
SPECTRUM_SAMPLES = 1 << 15
QUIET_PERCENTILE = 20
# A span the hum stands in for part of its length only shows no line at `QUIET_PERCENTILE`: the plan reads it again at
# this percentile, and `local_caps` then subtracts it only in the blocks it stands in.
PARTIAL_PERCENTILE = 75
# The refined fundamental stays this close to the family's nominal value.
REFINE_HZ = 0.5
# Fit frames (the plan's 100-200 ms), overlapping by half.
FRAME_S = 0.15
# The drift is read on harmonics up to this one (their phase turn per hop stays unambiguous to 1.6 Hz), held to
# `TRACK_MAX_HZ` from the reference, and steadied by a running median over this many frames.
TRACK_HARMONICS = 4
TRACK_MAX_HZ = 1.5
TRACK_MEDIAN_FRAMES = 9
# Each pass reads what drift the last one left, against its steadied harmonics.
TRACK_PASSES = 3
# Hum holds its level and phase from frame to frame and programme crossing a line does not: each harmonic's fitted
# amplitude is the running median over this many frames (1.2 s at 150 ms frames overlapping by half), so a voice or a
# note gliding through a line is not taken with it.
STEADY_FRAMES = 15
# The note guard: the quiet frames are those within this of the span's floor (the `QUIET_FLOOR_PERCENTILE` of the fit
# frames' levels), at most `QUIET_MAX_FRAMES` of them; a harmonic's level there must stand `QUIET_LINE_DB` over the
# quietest level a quarter or half a fundamental either side, and the subtracted amplitude is held to it plus `QUIET_MARGIN_DB`.
QUIET_FLOOR_PERCENTILE = 10
QUIET_SPREAD_DB = 3.0
QUIET_MAX_FRAMES = 400
QUIET_LINE_DB = 6.0
QUIET_MARGIN_DB = 3.0
RISE_MIN_HARMONICS = 2
# Hum that stands on part of the span only: when the span's quiet frames show no line (10% or more of it hum-free),
# the caps are read block by block, the quietest `LOCAL_QUIET_FRAMES` frames of each `LOCAL_BLOCK_S` block, and a
# block keeps them only where its fundamental and, with two or more harmonics fitted, a second harmonic stand (a held
# note on one line is not a series).
LOCAL_BLOCK_S = 3.0
LOCAL_QUIET_FRAMES = 3
# The edge-run read refuses what a held note on the mains lines looks like (review round 6: a bass note at 50/100/150
# Hz on the last 9-20 s of a span was deleted whole, at 50.3 Hz too): a run whose fundamental lies more than
# `EDGE_F0_TOLERANCE_HZ` from 50 or 60 Hz (mains holds within 0.2 Hz; a detuned note does not), or whose
# fundamental's line stands over `EDGE_MAX_LINE_DBFS` (tape hum sits near -40 dBFS; a bass note at -30), is left
# alone. Removing a note is worse than leaving hum.
EDGE_F0_TOLERANCE_HZ = 0.2
EDGE_MAX_LINE_DBFS = -34.0
RISE_MAX_DB = 30.0
RISE_PHASE_DEG = 30.0
STAGE_FAILURES = (OSError, RuntimeError, ValueError, MemoryError, np.linalg.LinAlgError)


def spectrum(signal, sample_rate, percentile=QUIET_PERCENTILE):
    """(freqs, quiet psd) of a mono signal: per bin the `percentile` over frames up to `SPECTRUM_SAMPLES` long.

    Hum is there in every frame and programme is not, so the quiet frames show the lines that a mean over the speech
    would bury.
    """
    length = int(min(len(signal), SPECTRUM_SAMPLES))
    freqs, _times, frames = scipy.signal.spectrogram(signal, sample_rate, nperseg=length, noverlap=length // 2)
    return freqs, np.percentile(frames, percentile, axis=1)


def line_excess_db(freqs, psd, hz, f0):
    """(excess in dB, peak frequency) of the line nearest `hz` over its neighbourhood within half a fundamental."""
    step = freqs[1] - freqs[0]
    tolerance = max(2.0 * step, 0.005 * hz)
    near = np.abs(freqs - hz) <= tolerance
    around = (np.abs(freqs - hz) <= f0 / 2.0) & ~near
    if not near.any() or not around.any():
        return 0.0, hz
    index = int(np.flatnonzero(near)[np.argmax(psd[near])])
    if not _is_peak(psd, index):
        return 0.0, hz
    floor = float(np.median(psd[around])) + 1e-30
    return 10.0 * np.log10(float(psd[index]) / floor + 1e-30), _parabolic(freqs, psd, index)


def _is_peak(psd, index):
    """Whether the bin is a local maximum: a line's own peak, not the skirt of a programme partial beside it."""
    left = psd[index - 1] if index > 0 else -np.inf
    right = psd[index + 1] if index + 1 < len(psd) else -np.inf
    return psd[index] >= left and psd[index] >= right


def _parabolic(freqs, psd, index):
    """The peak's frequency by a parabola through its bin and the two beside it (log power)."""
    if index <= 0 or index >= len(psd) - 1:
        return float(freqs[index])
    left, mid, right = np.log(psd[slice(index - 1, index + 2)] + 1e-30)
    denominator = left - 2.0 * mid + right
    offset = 0.5 * (left - right) / denominator if denominator < 0 else 0.0
    return float(freqs[index] + offset * (freqs[1] - freqs[0]))


def gate(freqs, psd, f0, sample_rate, count=MAX_HARMONICS):
    """[(harmonic, peak frequency)] of the harmonics of `f0` that stand over their neighbourhood."""
    kept = []
    for harmonic in range(1, count + 1):
        if harmonic * f0 >= 0.5 * sample_rate - f0:
            break
        excess, peak = line_excess_db(freqs, psd, harmonic * f0, f0)
        if excess >= LINE_MIN_EXCESS_DB:
            kept.append((harmonic, peak))
    return kept


def family(freqs, psd, sample_rate, nominal=None):
    """The mains fundamental to fit: `nominal` when given, else the one of 50 and 60 Hz whose lines stand further."""
    if nominal:
        return float(nominal)
    scores = [sum(line_excess_db(freqs, psd, k * hz, hz)[0] for k, _peak in gate(freqs, psd, hz, sample_rate)) for hz in MAINS_HZ]
    return MAINS_HZ[int(np.argmax(scores))] if max(scores) > 0 else None


def refine(lines, nominal):
    """The fundamental the kept lines agree on, held within `REFINE_HZ` of the nominal value."""
    estimate = float(np.median([peak / harmonic for harmonic, peak in lines]))
    return float(np.clip(estimate, nominal - REFINE_HZ, nominal + REFINE_HZ))


def frame_starts(length, frame, hop):
    """Starts of the fit frames over `length` samples, the last one ending at the span's end."""
    starts = list(range(0, max(length - frame, 0) + 1, hop))
    if starts[-1] + frame < length:
        starts.append(length - frame)
    return np.asarray(starts, dtype=np.int64)


def _basis(phase, harmonics):
    """Cosines and sines of each harmonic of a phase track, one column each."""
    angles = np.outer(phase, harmonics)
    return np.hstack([np.cos(angles), np.sin(angles)])


def fit_frames(signal, phase, harmonics, starts, frame):
    """Each frame's complex harmonic amplitudes, least squares against the phase track ([frames, harmonics]).

    The squares are weighted by a Hann window, so a programme partial a few hertz off a line leaks into the fit as
    little as into a Hann-windowed transform, not as into a rectangular one.
    """
    count = len(harmonics)
    coefficients = np.zeros((len(starts), count), dtype=np.complex128)
    weights = np.sqrt(scipy.signal.get_window("hann", frame, fftbins=False) + 1e-3)
    for row, start in enumerate(starts):
        piece = slice(start, start + frame)
        basis = _basis(phase[piece], harmonics) * weights[:, None]
        solution = np.linalg.lstsq(basis, signal[piece] * weights, rcond=None)[0]
        coefficients[row] = solution[:count] - 1j * solution[count:]
    return coefficients


def steady(coefficients):
    """Each harmonic's fitted amplitude, the running median of its real and imaginary parts over `STEADY_FRAMES`."""
    size = min(STEADY_FRAMES, len(coefficients))
    real = scipy.ndimage.median_filter(coefficients.real, size=(size, 1), mode="nearest")
    imag = scipy.ndimage.median_filter(coefficients.imag, size=(size, 1), mode="nearest")
    return real + 1j * imag


def resynthesise(coefficients, phase, harmonics, starts, frame):
    """The fitted hum over the span: each frame's harmonics, overlap-added under a Hann window."""
    hum = np.zeros(len(phase))
    weight = np.zeros(len(phase))
    window = scipy.signal.get_window("hann", frame, fftbins=False) + 1e-6
    for row, start in enumerate(starts):
        piece = slice(start, start + frame)
        carrier = np.exp(1j * np.outer(phase[piece], harmonics))
        hum[piece] += window[: len(carrier)] * np.real(carrier @ coefficients[row])
        weight[piece] += window[: len(carrier)]
    return hum / np.maximum(weight, 1e-12)


def drift_hz(coefficients, harmonics, hop, sample_rate):
    """Each frame's offset from the reference frequency, from the low harmonics' phase turn between frames."""
    low = harmonics <= TRACK_HARMONICS
    if len(coefficients) < 2 or not low.any():
        return np.zeros(len(coefficients))
    turn = coefficients[1:, low] * np.conj(coefficients[:-1, low])
    per_hz = np.angle(turn) / (2.0 * np.pi * harmonics[low] * hop / sample_rate)
    offsets = np.sum(np.abs(turn) * per_hz, axis=1) / (np.sum(np.abs(turn), axis=1) + 1e-30)
    offsets = np.concatenate(([offsets[0]], 0.5 * (offsets[1:] + offsets[:-1]), [offsets[-1]]))
    offsets = scipy.signal.medfilt(offsets, TRACK_MEDIAN_FRAMES) if len(offsets) >= TRACK_MEDIAN_FRAMES else offsets
    return np.clip(offsets, -TRACK_MAX_HZ, TRACK_MAX_HZ)


def tracked_phase(f0, offsets, starts, frame, length, sample_rate):
    """The fundamental's phase per sample: the reference plus the frames' offsets, interpolated between frame centres."""
    centres = starts + frame / 2.0
    frequency = f0 + np.interp(np.arange(length), centres, offsets)
    return 2.0 * np.pi * np.cumsum(frequency) / sample_rate


def estimate_hum(signal, sample_rate, nominal=None):
    """The hum in a mono signal, tracked and fitted; None when no mains family stands out, when no harmonic shows in
    the quiet frames (`quiet_caps`), or when the signal is shorter than one fit frame (`FRAME_S`): a span that short
    holds too few mains periods to fit, and one sample made the spectrum's peak search index past its single bin."""
    signal = np.asarray(signal, dtype=np.float64)
    if len(signal) < round(FRAME_S * sample_rate):
        return None
    planned = plan(signal, sample_rate, nominal)
    return None if planned is None else fit_hum(signal, sample_rate, *planned)


def _series(freqs, psd, f0, sample_rate):
    """The gated lines of `f0`'s series, empty when there is no family or no line at the fundamental."""
    lines = gate(freqs, psd, f0, sample_rate) if f0 else []
    return lines if lines and lines[0][0] == 1 else []


def _read(signal, sample_rate, nominal, percentile):
    """(freqs, psd, fundamental, gated lines) of the span's spectrum at `percentile`."""
    freqs, psd = spectrum(signal, sample_rate, percentile)
    f0 = family(freqs, psd, sample_rate, nominal)
    return freqs, psd, f0, _series(freqs, psd, f0, sample_rate)


def block_spectrum(signal, sample_rate):
    """(freqs, psd) of a mono signal: per bin the largest, over time, of the median over `LOCAL_BLOCK_S` of frames,
    so hum standing on a few seconds at one end of a long span (under a quarter of it, which the
    `PARTIAL_PERCENTILE` misses) shows its lines while a partial that crosses a line for one frame does not."""
    length = int(min(len(signal), SPECTRUM_SAMPLES))
    freqs, _times, frames = scipy.signal.spectrogram(signal, sample_rate, nperseg=length, noverlap=length // 2)
    size = max(1, min(frames.shape[1], int(round(LOCAL_BLOCK_S * sample_rate / max(1, length - length // 2)))))
    return freqs, np.max(scipy.ndimage.median_filter(frames, size=(1, size), mode="nearest"), axis=1)


def _read_blocks(signal, sample_rate, nominal):
    """As `_read`, on `block_spectrum`."""
    freqs, psd = block_spectrum(signal, sample_rate)
    f0 = family(freqs, psd, sample_rate, nominal)
    return freqs, psd, f0, _series(freqs, psd, f0, sample_rate)


def _first_series(signal, sample_rate, nominal):
    """`_read` at `QUIET_PERCENTILE`, else at `PARTIAL_PERCENTILE`, else on `block_spectrum`: the first that shows a
    series (the last one read when none does)."""
    read = _read(signal, sample_rate, nominal, QUIET_PERCENTILE)
    for reader in (lambda: _read(signal, sample_rate, nominal, PARTIAL_PERCENTILE), lambda: _read_blocks(signal, sample_rate, nominal)):
        read = read if read[3] else reader()
    return read


def plan(signal, sample_rate, nominal=None):
    """(refined fundamental, harmonics to fit) of the span's mains series, or None when it carries none."""
    freqs, psd, f0, lines = _first_series(signal, sample_rate, nominal)
    if not lines:
        return None
    f0 = refine(lines, f0)
    lines = gate(freqs, psd, f0, sample_rate) or lines
    return f0, np.array([harmonic for harmonic, _peak in lines], dtype=np.float64)


def fit_hum(signal, sample_rate, f0, harmonics):
    """The series tracked from `f0` and fitted harmonic by harmonic, frame by frame, each harmonic held to its quiet
    level (`quiet_caps`), resynthesised over the signal; None when no harmonic shows in the quiet frames."""
    frame = int(min(len(signal), round(FRAME_S * sample_rate)))
    hop = max(1, frame // 2)
    starts = frame_starts(len(signal), frame, hop)
    offsets = np.zeros(len(starts))
    phase = tracked_phase(f0, offsets, starts, frame, len(signal), sample_rate)
    for _ in range(TRACK_PASSES):
        offsets = offsets + drift_hz(steady(fit_frames(signal, phase, harmonics, starts, frame)), harmonics, hop, sample_rate)
        phase = tracked_phase(f0, offsets, starts, frame, len(signal), sample_rate)
    coefficients = steady(fit_frames(signal, phase, harmonics, starts, frame))
    caps = quiet_caps(signal, sample_rate, f0, harmonics, starts, frame, coefficients)
    if not caps.any():
        return None
    coefficients = capped(coefficients, caps)
    return resynthesise(coefficients, phase, harmonics, starts, frame)


def quiet_frames(signal, starts, frame):
    """Starts of the fit frames whose level lies within `QUIET_SPREAD_DB` of these frames' quiet floor (digital zeros
    left out, a mute carries no hum to read), the quietest `QUIET_MAX_FRAMES` of them."""
    levels = np.array([np.sqrt(np.mean(signal[slice(start, start + frame)] ** 2)) for start in starts])
    live = levels > 0
    if not live.any():
        return starts[:0]
    decibels = 20.0 * np.log10(levels[live])
    floor = np.percentile(decibels, QUIET_FLOOR_PERCENTILE)
    chosen = starts[live][decibels <= floor + QUIET_SPREAD_DB]
    order = np.argsort(decibels[decibels <= floor + QUIET_SPREAD_DB])
    return chosen[order[:QUIET_MAX_FRAMES]]


def line_levels(signal, sample_rate, hz, starts, frame):
    """The median over the frames of the Hann-windowed amplitude at each frequency in `hz` ([len(hz)])."""
    window = scipy.signal.get_window("hann", frame, fftbins=False)
    carrier = np.exp(-2j * np.pi * np.outer(np.arange(frame) / sample_rate, hz)) * window[:, None]
    pieces = np.stack([signal[slice(start, start + frame)] for start in starts])
    return np.median(2.0 * np.abs(pieces @ carrier) / np.sum(window), axis=0)


def quiet_caps(signal, sample_rate, f0, harmonics, starts, frame, levels=None):
    """Each frame's largest amplitude to subtract per harmonic ([frames, harmonics]): the span's quiet cap
    (`window_caps` over every frame) times the frame's common rise (`common_rise`), so hum that steps or rises is
    held to its loud level where it is loud while a note on one harmonic is held to the quiet level. A span with no
    live frame reads no hum (zeros)."""
    caps = window_caps(signal, sample_rate, f0, harmonics, starts, frame)
    if np.isnan(caps).any():
        return np.zeros((len(starts), len(harmonics)))
    if not caps.any():
        return local_caps(signal, sample_rate, f0, harmonics, starts, frame)
    return caps[None, :] * common_rise(levels, caps, len(starts))[:, None]


def local_caps(signal, sample_rate, f0, harmonics, starts, frame):
    """Each frame's caps from its `LOCAL_BLOCK_S` block ([frames, harmonics]): the block's quietest
    `LOCAL_QUIET_FRAMES` frames read as `window_caps` reads the span's (`series_caps`), so the blocks the hum stands
    in (`edge_runs`) are subtracted and the hum-free ones left alone; the larger of the block's and its neighbours' caps, so the
    block the hum starts or stops in (its quietest frames hum-free) is subtracted too."""
    block = np.asarray(starts) // max(1, int(round(LOCAL_BLOCK_S * sample_rate)))
    energy = np.concatenate(([0.0], np.cumsum(np.square(signal))))
    order = np.lexsort((energy[starts + frame] - energy[starts], block))
    first = np.searchsorted(block[order], np.arange(block[-1] + 1))
    rank = np.arange(len(order)) - np.repeat(first, np.diff(np.append(first, len(order))))
    quiet = order[rank < LOCAL_QUIET_FRAMES]
    blocks = edge_runs(series_caps(signal, sample_rate, f0, harmonics, starts[quiet], block[quiet], frame))
    blocks = blocks if plausible_edge(blocks, f0) else np.zeros_like(blocks)
    padded = np.pad(blocks, ((1, 1), (0, 0)))
    return np.maximum(np.maximum(padded[:-2], padded[2:]), blocks)[block]


def edge_runs(blocks):
    """The block caps ([blocks, harmonics]) kept only on the run of standing blocks that reaches the span's start or
    end: hum that starts or stops inside a span stands on to one of its ends, while a note or a phrase on the mains
    lines between pauses stands in the middle and is left alone. A block whose fundamental stands more than
    `RISE_MAX_DB` under the loudest block's is the noise's chance alignment, not hum, and stands in no run."""
    loud = blocks[:, 0] >= 10.0 ** (-RISE_MAX_DB / 20.0) * blocks[:, 0].max(initial=0.0)
    labels, _count = scipy.ndimage.label(loud & (blocks[:, 0] > 0))
    edge = np.setdiff1d(labels[[0, -1]], [0])
    return np.where(np.isin(labels, edge)[:, None], blocks, 0.0)


def plausible_edge(blocks, f0):
    """Whether an edge run's caps ([blocks, harmonics]) can be tape hum: its fundamental within
    `EDGE_F0_TOLERANCE_HZ` of 50 or 60 Hz and its line no louder than `EDGE_MAX_LINE_DBFS`. Hum and a held note on
    the mains lines are both a steady series that reaches an end of the span; these two are what tells them apart."""
    mains = min(abs(f0 - hz) for hz in MAINS_HZ) <= EDGE_F0_TOLERANCE_HZ
    line = blocks[:, 0].max(initial=0.0) * 10.0 ** (-QUIET_MARGIN_DB / 20.0)
    return bool(mains and line <= 10.0 ** (EDGE_MAX_LINE_DBFS / 20.0))


def series_caps(signal, sample_rate, f0, harmonics, chosen, owner, frame):
    """Per block (`owner` of each `chosen` start, sorted, every block present) the cap per harmonic: as `window_caps`,
    the median line level over its frames plus `QUIET_MARGIN_DB` where it stands, zeros unless the fundamental and,
    with two or more harmonics, a second one stand ([blocks, harmonics]). One transform for every block."""
    offsets = np.array([0.0, -0.5, -0.25, 0.25, 0.5]) * f0
    window = scipy.signal.get_window("hann", frame, fftbins=False)
    hz = (harmonics[None, :] * f0 + offsets[:, None]).ravel()
    carrier = np.exp(-2j * np.pi * np.outer(np.arange(frame) / sample_rate, hz)) * window[:, None]
    pieces = np.stack([signal[slice(start, start + frame)] for start in chosen])
    amplitudes = 2.0 * np.abs(pieces @ carrier) / np.sum(window)
    bounds = np.flatnonzero(np.diff(owner)) + 1
    levels = np.stack([np.median(part, axis=0) for part in np.split(amplitudes, bounds)]).reshape(-1, len(offsets), len(harmonics))
    line = levels[:, 0]
    standing = (line > 0) & (line >= 10.0 ** (QUIET_LINE_DB / 20.0) * levels[:, 1:].min(axis=1))
    series = standing[:, 0] & (np.count_nonzero(standing, axis=1) >= min(RISE_MIN_HARMONICS, len(harmonics)))
    return np.where(standing & series[:, None], line * 10.0 ** (QUIET_MARGIN_DB / 20.0), 0.0)


def common_rise(levels, caps, count):
    """Each frame's rise of the hum over its quiet level: the least ratio, over the harmonics standing in the quiet
    frames, of the frame's fitted amplitude (`levels`, [frames, harmonics]) to its cap, times the cap's margin, held to
    1-`RISE_MAX_DB`. Hum rises on every harmonic at once; a note, a crescendo or programme after a step-down lifts one
    harmonic, or a few, and leaves the least of them at the quiet level. A bass note or chord whose partials lift every
    standing line also lifts the least ratio, so a rise stands only where its run keeps the hum's phase
    (`continuous_runs`, on complex `levels`). 1 throughout with no levels or fewer than `RISE_MIN_HARMONICS` standing
    harmonics."""
    standing = caps > 0
    if levels is None or np.count_nonzero(standing) < RISE_MIN_HARMONICS:
        return np.ones(count)
    ratio = np.min(np.abs(levels[:, standing]) / caps[standing], axis=1) * 10.0 ** (QUIET_MARGIN_DB / 20.0)
    rise = np.clip(ratio, 1.0, 10.0 ** (RISE_MAX_DB / 20.0))
    return np.where(continuous_runs(levels[:, standing], rise > 1.0), rise, 1.0)


def continuous_runs(levels, raised):
    """The raised frames whose run keeps its phase across both of its edges ([frames]): hum that steps or rises
    carries its phase on, frame to frame, on every harmonic, while a note or chord entering on the hum's lines puts
    its own phase there (within `RISE_PHASE_DEG` on each standing harmonic of `levels`, [frames, harmonics];
    real levels carry no phase and keep every run; a non-finite level at an edge breaks
    its run, as a zero one does)."""
    labels, _count = scipy.ndimage.label(raised)
    edges = np.flatnonzero(np.diff(raised.astype(np.int8)))
    turn = np.real(levels[edges + 1] * np.conj(levels[edges])) / np.maximum(np.abs(levels[edges + 1] * levels[edges]), 1e-30)
    turn = np.where(np.isfinite(turn), turn, -1.0)
    broken = np.min(turn, axis=1, initial=1.0) < np.cos(np.radians(RISE_PHASE_DEG))
    rejected = labels[edges[broken]] + labels[edges[broken] + 1]
    return raised & ~np.isin(labels, rejected)


def window_caps(signal, sample_rate, f0, harmonics, starts, frame):
    """The quiet cap per harmonic: its level in the quiet frames of `starts` plus `QUIET_MARGIN_DB`, or 0 where those
    frames show no line (`QUIET_LINE_DB` over the quietest of the levels a quarter and half a fundamental either
    side: the least a programme partial beside the line can lift); NaN when they hold no live frame."""
    quiet = quiet_frames(signal, starts, frame)
    if not len(quiet):
        return np.full(len(harmonics), np.nan)
    offsets = np.array([0.0, -0.5, -0.25, 0.25, 0.5]) * f0
    levels = line_levels(signal, sample_rate, (harmonics[None, :] * f0 + offsets[:, None]).ravel(), quiet, frame)
    levels = levels.reshape(len(offsets), len(harmonics))
    line = levels[0]
    standing = line >= 10.0 ** (QUIET_LINE_DB / 20.0) * levels[1:].min(axis=0)
    return np.where(standing, line * 10.0 ** (QUIET_MARGIN_DB / 20.0), 0.0)


def capped(coefficients, caps):
    """The coefficients with each harmonic's magnitude held to its cap (one per harmonic, or one per frame and
    harmonic), the phase kept."""
    magnitude = np.abs(coefficients)
    return coefficients * np.minimum(1.0, np.atleast_2d(caps) / np.maximum(magnitude, 1e-30))


def _nominal(span, strategy):
    """The span's own fundamental, else the scanner's mains report, else None (read from the span)."""
    for key in ("f0_hz", "mains_hz"):
        if span.meta.get(key):
            return float(span.meta[key])
    return _scanner_notch_hz(strategy) or None


def _estimator(strategy):
    """`defect_span_apply.patch`'s estimate for one hum span's channel."""

    def estimate(signal, start, end, sample_rate, span):
        return estimate_hum(signal[start:end], sample_rate, _nominal(span, strategy))

    return estimate


def merged(found):
    """The hum spans with each overlapping run joined into one (`spans` sorts them by start).

    `defect_span_apply.patch` patches the spans in turn, and a span estimated after an overlapping one read audio that
    span had already patched: the second fit took the first's residual for hum. A joined span is fitted once, on the
    unpatched input. Spans overlap when one starts before the other ends and they share a channel; the joined span
    covers the channels of both and keeps the first one's meta (its fundamental).
    """
    joined = []
    for span in found:
        if joined and _overlap(joined[-1], span):
            joined[-1] = _joined(joined[-1], span)
        else:
            joined.append(span)
    return joined


def _overlap(first, second):
    """Whether `second` (starting no earlier) starts inside `first` and shares a channel with it."""
    return second.start < first.end and bool(set(first.channels) & set(second.channels))


def _joined(first, second):
    """One span over two overlapping ones."""
    channels = tuple(sorted(set(first.channels) | set(second.channels)))
    severity = max(first.severity, second.severity)
    return defect_span_apply.Span(first.start, max(first.end, second.end), channels, severity, first.meta)


def apply_when_needed(source_wav, audio_dir, strategy=None):
    """Subtracts the mains hum in the defect map's hum spans; returns the new path, or the input untouched."""
    if not TWO_PASS_HUM_SUBTRACT:
        return source_wav
    try:
        return _apply(source_wav, audio_dir, strategy)
    except STAGE_FAILURES as exc:
        reraise_unrecoverable(exc)
        log_msg(f"    [Hum Subtract] Skipped after failure: {exc}", level="WARNING")
        return source_wav


def _apply(source_wav, audio_dir, strategy):
    """The subtraction on the map's hum spans; the input when there are none or none changed."""
    found = merged(defect_span_apply.spans_in_file(defect_span_apply.load(strategy), "hum", source_wav))
    if not found:
        log_msg("    [Hum Subtract] Skipped: no hum span in the defect map.")
        return source_wav
    output_dir = Path(audio_dir) / "hum_subtract"
    output_dir.mkdir(parents=True, exist_ok=True)
    target = stage_output(output_dir, "dehummed", source_wav)
    changed = defect_span_apply.patch(source_wav, target, found, _estimator(strategy), 0)
    if not changed:
        target.unlink(missing_ok=True)
        log_msg(f"    [Hum Subtract] Skipped: no mains line stands out in {len(found)} span(s).")
        return source_wav
    log_msg(f"    [Hum Subtract] Subtracted the hum in {changed} of {len(found)} span(s).")
    return target
