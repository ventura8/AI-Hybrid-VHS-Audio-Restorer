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
Hum standing on a run of blocks at one end of a span only (`local_caps`) cannot be told from a held note on the
mains lines by the span's signal alone, so each such run is judged on its own against the tape's hum elsewhere
(`tape_evidence`, read on the other hum spans of the defect map whose quiet frames show the series): it is
subtracted only where its fundamental lies within `f0_tolerance` of a hum fundamental measured on the nearest hum
spans either side on the same channel (the transport's speed moves both, and the mains drifts with the time between
them) and its level within `EDGE_LEVEL_BELOW_DB` under to `EDGE_LEVEL_ABOVE_DB` over that hum's. Evidence must look
like hum (`hum_like`): its fundamental holds its level through the span and its third harmonic stands. A tape with no
hum elsewhere subtracts no edge run.
Key `two_pass_hum_subtract`, off until the AI ear confirms it. The speed should be corrected first, so the harmonics
stay narrow; this tracks what drift is left.
"""

import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
import scipy.fft
import scipy.ndimage
import scipy.signal
import soundfile as sf

from . import defect_span_apply
from .config import TWO_PASS_HUM_SUBTRACT
from .filters import MAINS_FUNDAMENTAL_BY_HARMONIC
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
# An edge run is hum only where the tape's hum elsewhere agrees (review round 7: round 6's absolute bars, 0.2 Hz from
# 50 or 60 Hz and -34 dBFS, left loud hum and hum at 50.25 Hz whole and took a quiet note on 50 Hz): its fundamental
# within `EDGE_F0_TOLERANCE_HZ` of a hum fundamental measured on another hum span (mains wanders about 0.05 Hz; a
# note a few cents off is 0.1 Hz or more away) and its level within `EDGE_LEVEL_TOLERANCE_DB` of that hum's.
# Removing a note is worse than leaving hum.
EDGE_F0_TOLERANCE_HZ = 0.12
# Review round 8: the mains drifts (0.15 Hz over an hour refused at 0.12 Hz), so the tolerance grows by
# `EDGE_DRIFT_HZ_PER_S` with the time between the run's span and the evidence's, up to `EDGE_DRIFT_MAX_SHARE` of the
# evidence's fundamental (0.15 Hz at 50 Hz) over `EDGE_F0_TOLERANCE_HZ`. A note that far off a drifted hum's
# fundamental is taken: the trade for following the drift.
EDGE_DRIFT_HZ_PER_S = 0.3 / 3600.0
EDGE_DRIFT_MAX_SHARE = 0.003
# A run's level may sit this far under or over the nearest hum's (the recording level changes between scenes; round 7
# refused 6 dB either way). Over stays at 6 dB: a held note on the hum's fundamental 9.5 dB over it carries the same
# falling series as hum and holds as steadily, so its level is all that refuses it. A quiet note on the hum's
# fundamental within 20 dB under is taken: its fundamental is the guard there.
EDGE_LEVEL_BELOW_DB = 20.0
EDGE_LEVEL_ABOVE_DB = 6.0
# Evidence looks like hum, not a held note: its fundamental's level in each `PERSIST_FRAME_S` frame stays within
# `PERSIST_DROP_DB` of its median in all but `PERSIST_PERCENTILE` percent of them (a note has an onset and a decay,
# and its level follows the programme), and its third harmonic stands (`HUM_ODD_HARMONIC`: a transformer's hum is
# rich in odd harmonics, a note's partials fall off and a sine-like bass note shows none).
PERSIST_FRAME_S = 1.0
PERSIST_DROP_DB = 6.0
PERSIST_PERCENTILE = 10
HUM_ODD_HARMONIC = 3
# Review round 9: a held note with a third partial (square or sawtooth bass, organ, synth) that lasts the whole
# `EVIDENCE_MAX_S` window passed both. Hum's level stays fixed while the programme moves, a note's follows its own
# release and the programme: the fundamental's persistence is read over the whole evidence span, up to
# `PERSIST_MAX_S`, so a note's release past the first 20 s refuses it, and its level must not follow the programme's
# broadband level (the frame's level above `BROADBAND_LOW_HZ`, clear of the mains series' strong lines): where that
# level moves `COUPLING_MIN_RANGE_DB` or more between frames, a correlation of the two levels in dB over
# `COUPLING_MAX_R` is a note riding the programme. Hum under speech or music holds while the programme moves (r near
# 0). A note held at one level through the whole span over a steady floor is still taken: nothing in the audio
# tells it from hum.
PERSIST_MAX_S = 600.0
BROADBAND_LOW_HZ = 400.0
COUPLING_MIN_RANGE_DB = 6.0
COUPLING_MAX_R = 0.6
# Review round 10: round 9 read the persistence on the 20 s middle only; it now streams the whole span, up to
# `PERSIST_MAX_S`, `PERSIST_BLOCK_FRAMES` frames at a time, so memory does not grow with the span. A coupling read
# on fewer than `COUPLING_MIN_FRAMES` frames refuses nothing (with 2-4 frames r over 0.6 comes by chance). Bass at
# the mains bin that swells with the programme adds to the fundamental's level, so a note is refused only where the
# `HUM_ODD_HARMONIC` follows the programme too: hum's third line holds under a kick and a bass, a note's partials
# ride it. The broadband level is read on a Hann-windowed frame with the bins within `MAINS_GUARD_HZ` of each mains
# harmonic left out.
COUPLING_MIN_FRAMES = 8
PERSIST_BLOCK_FRAMES = 30
MAINS_GUARD_HZ = 3.0
# Review round 11: the fundamental was read on the middle 20 s only, and a tape's speed drift (1-2 % over 10
# minutes, 0.5-1 Hz at 50 Hz) moved the hum off it far from the middle: the frames there read 2-6 dB low and real
# hum was refused. Each `PERSIST_BLOCK_FRAMES` block now reads its own fundamental within `TRACK_MAX_HZ` of the
# span's (`block_f0`), and both the line levels and the broadband guard are centred on it.
# Review round 12: a free block was taken by a bass partial on a harmonic (G3 = 4 x 49 Hz at 10x the hum read 49.0 Hz)
# and by a note near mains where the hum had stopped (51 Hz). The blocks are now read outward from the middle one,
# where the span's fundamental was measured, each within `BLOCK_DRIFT_HZ` of its neighbour's (3 % over 10 minutes is
# 0.075 Hz a block); the chosen fundamental needs its own line standing there and one more of its low harmonics
# peaking there, and a block with none shows no hum (its lines read 0) and hands its neighbour's on. A line stands
# where it is `BLOCK_LINE_DB` over that harmonic's median power across `TRACK_MAX_HZ` either side (a noise peak does
# not); the fundamental need not peak, as a drifting line's chirp spectrum ripples over its top. A block reads all
# of its audio (the transform is padded to 100 s anyway).
# Review round 13: a note 0.25-1.5 Hz off the hum with a second partial, held in the middle block only, took the
# anchor and every other block missed the hum within `BLOCK_DRIFT_HZ`: real hum was refused. The anchor is now the
# median of the blocks' own supported fundamentals (`consensus_f0`), each read within `TRACK_MAX_HZ` of the span's.
# A decaying bass line fills the median over `TRACK_MAX_HZ` (hum 15-20 dB over the noise stood 4-6 dB over it): a
# line now also stands where it stands `BLOCK_LINE_DB` over the `LINE_QUIET_PERCENTILE` percentile of its bin over
# the block's `LINE_QUIET_FRAME_S` frames (`quiet_power`), which hum holds in every frame and a note only while it
# sounds.
# Review round 14: weak hum (10 dB over the noise) with only odd harmonics under speech stood its third harmonic
# 8.9 dB over the block median in one block and was refused; a supporting low harmonic now stands at
# `BLOCK_SUPPORT_DB` (the fundamental still at `BLOCK_LINE_DB`; 6 dB lost a drifting hum under music). A zero quiet
# floor no longer lets every candidate stand, and an even count of block fundamentals anchors on the lower median.
# A fundamental is measured on at most `EVIDENCE_MAX_S` of audio, as the peak over `TRACK_MAX_HZ` either side of its
# nominal value of the summed power of the low harmonics, on a transform zero-padded to `F0_RESOLUTION_HZ` bins.
# The tape's evidence for a span is read on the hum spans nearest it in time, at most `EVIDENCE_MAX_SPANS` of them
# (half either side), each read once and the nearest one on each side showing hum on the channel kept.
EVIDENCE_MAX_S = 20.0
BLOCK_DRIFT_HZ = 0.2
BLOCK_LINE_DB = 10.0
BLOCK_SUPPORT_DB = 8.0
LINE_QUIET_FRAME_S = 4.0
LINE_QUIET_PERCENTILE = 25
LINE_QUIET_MIN_FRAMES = 3
F0_RESOLUTION_HZ = 0.01
EVIDENCE_MAX_SPANS = 12
# `block_spectrum` reads this many transforms at a time, so its memory does not grow with the span.
BLOCK_CHUNK_FRAMES = 32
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
    """Each frame's offset from the phase turn of the low harmonics over each actual hop (in samples)."""
    low = harmonics <= TRACK_HARMONICS
    if len(coefficients) < 2 or not low.any():
        return np.zeros(len(coefficients))
    turn = coefficients[1:, low] * np.conj(coefficients[:-1, low])
    per_hz = np.angle(turn) / (2.0 * np.pi * harmonics[low] * np.reshape(hop, (-1, 1)) / sample_rate)
    offsets = np.sum(np.abs(turn) * per_hz, axis=1) / (np.sum(np.abs(turn), axis=1) + 1e-30)
    offsets = np.concatenate(([offsets[0]], 0.5 * (offsets[1:] + offsets[:-1]), [offsets[-1]]))
    offsets = scipy.signal.medfilt(offsets, TRACK_MEDIAN_FRAMES) if len(offsets) >= TRACK_MEDIAN_FRAMES else offsets
    return np.clip(offsets, -TRACK_MAX_HZ, TRACK_MAX_HZ)


def tracked_phase(f0, offsets, starts, frame, length, sample_rate):
    """The fundamental's phase per sample: the reference plus the frames' offsets, interpolated between frame centres."""
    centres = starts + frame / 2.0
    frequency = f0 + np.interp(np.arange(length), centres, offsets)
    return 2.0 * np.pi * np.cumsum(frequency) / sample_rate


def estimate_hum(signal, sample_rate, nominal=None, evidence=()):
    """The hum in a mono signal, tracked and fitted; None when no mains family stands out, when no harmonic shows in
    the quiet frames (`quiet_caps`), or when the signal is shorter than one fit frame (`FRAME_S`): a span that short
    holds too few mains periods to fit, and one sample made the spectrum's peak search index past its single bin.
    `evidence` is the tape's hum elsewhere, `(fundamental, level[, seconds away])` entries (`tape_evidence`) or a
    callable returning them, which an edge run must agree with (`local_caps`)."""
    signal = np.asarray(signal, dtype=np.float64)
    if len(signal) < round(FRAME_S * sample_rate):
        return None
    planned = plan(signal, sample_rate, nominal)
    return None if planned is None else fit_hum(signal, sample_rate, *planned, evidence=evidence)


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
    `PARTIAL_PERCENTILE` misses) shows its lines while a partial that crosses a line for one frame does not.

    Read `BLOCK_CHUNK_FRAMES` transforms at a time, each chunk with the filter's width of neighbours either side and
    held in float32 (the whole spectrogram and its filtered copy cost 8.3 GB an hour at 44.1 kHz)."""
    length = int(min(len(signal), SPECTRUM_SAMPLES))
    step = max(1, length - length // 2)
    count = max(1, (len(signal) - length) // step + 1)
    size = max(1, min(count, int(round(LOCAL_BLOCK_S * sample_rate / step))))
    chunks = [_chunk_peak(signal, sample_rate, (length, step, count, size), first) for first in range(0, count, BLOCK_CHUNK_FRAMES)]
    return chunks[0][0], np.max([peak for _freqs, peak in chunks], axis=0).astype(np.float64)


def _chunk_peak(signal, sample_rate, shape, first):
    """(freqs, per-bin largest filtered power) of the transforms `first` to `first + BLOCK_CHUNK_FRAMES`."""
    length, step, count, size = shape
    low, high = max(0, first - size), min(count, first + BLOCK_CHUNK_FRAMES + size)
    piece = signal[slice(low * step, (high - 1) * step + length)]
    freqs, _times, frames = scipy.signal.spectrogram(piece, sample_rate, nperseg=length, noverlap=length // 2)
    filtered = scipy.ndimage.median_filter(frames.astype(np.float32), size=(1, size), mode="nearest")
    return freqs, np.max(filtered[:, slice(first - low, min(count, first + BLOCK_CHUNK_FRAMES) - low)], axis=1)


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
    lines = _series(freqs, psd, f0, sample_rate)
    if not lines:
        return None
    return f0, np.array([harmonic for harmonic, _peak in lines], dtype=np.float64)


def fit_hum(signal, sample_rate, f0, harmonics, evidence=()):
    """The series tracked from `f0` and fitted harmonic by harmonic, frame by frame, each harmonic held to its quiet
    level (`quiet_caps`), resynthesised over the signal; None when no harmonic shows in the quiet frames."""
    frame = int(min(len(signal), round(FRAME_S * sample_rate)))
    hop = max(1, frame // 2)
    starts = frame_starts(len(signal), frame, hop)
    hops = np.diff(starts)
    offsets = np.zeros(len(starts))
    phase = tracked_phase(f0, offsets, starts, frame, len(signal), sample_rate)
    for _ in range(TRACK_PASSES):
        offsets = offsets + drift_hz(steady(fit_frames(signal, phase, harmonics, starts, frame)), harmonics, hops, sample_rate)
        phase = tracked_phase(f0, offsets, starts, frame, len(signal), sample_rate)
    coefficients = steady(fit_frames(signal, phase, harmonics, starts, frame))
    caps = quiet_caps(signal, sample_rate, f0, harmonics, starts, frame, coefficients, evidence)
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


def quiet_caps(signal, sample_rate, f0, harmonics, starts, frame, levels=None, evidence=()):
    """Each frame's largest amplitude to subtract per harmonic ([frames, harmonics]): the span's quiet cap
    (`window_caps` over every frame) times the frame's common rise (`common_rise`), so hum that steps or rises is
    held to its loud level where it is loud while a note on one harmonic is held to the quiet level. A span with no
    live frame reads no hum (zeros)."""
    caps = window_caps(signal, sample_rate, f0, harmonics, starts, frame)
    if np.isnan(caps).any():
        return np.zeros((len(starts), len(harmonics)))
    if not caps.any():
        return local_caps(signal, sample_rate, (f0, harmonics, evidence), starts, frame)
    return caps[None, :] * common_rise(levels, caps, len(starts))[:, None]


def local_caps(signal, sample_rate, series, starts, frame):
    """Each frame's caps from its `LOCAL_BLOCK_S` block ([frames, harmonics]): the block's quietest
    `LOCAL_QUIET_FRAMES` frames read as `window_caps` reads the span's (`series_caps`), so the blocks the hum stands
    in (`edge_runs`) are subtracted and the hum-free ones left alone; the larger of the block's and its neighbours' caps, so the
    block the hum starts or stops in (its quietest frames hum-free) is subtracted too. `series` is
    `(f0, harmonics, evidence)`; each edge run keeps its caps only where the tape's hum agrees (`judged_runs`)."""
    f0, harmonics, evidence = series
    block = np.asarray(starts) // max(1, int(round(LOCAL_BLOCK_S * sample_rate)))
    energy = np.concatenate(([0.0], np.cumsum(np.square(signal))))
    order = np.lexsort((energy[starts + frame] - energy[starts], block))
    first = np.searchsorted(block[order], np.arange(block[-1] + 1))
    rank = np.arange(len(order)) - np.repeat(first, np.diff(np.append(first, len(order))))
    quiet = order[rank < LOCAL_QUIET_FRAMES]
    blocks = edge_runs(series_caps(signal, sample_rate, f0, harmonics, starts[quiet], block[quiet], frame))
    blocks = judged_runs(signal, sample_rate, (f0, harmonics, evidence), blocks)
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


def judged_runs(signal, sample_rate, series, blocks):
    """The edge runs' caps ([blocks, harmonics]), each run judged on its own (`agrees`): a note at one end of the
    span does not cancel hum at the other. `series` is `(f0, harmonics, evidence)`."""
    blocks = blocks.copy()
    labels, count = scipy.ndimage.label(blocks[:, 0] > 0)
    width = max(1, int(round(LOCAL_BLOCK_S * sample_rate)))
    for label in range(1, count + 1):
        where = np.flatnonzero(labels == label)
        piece = signal[slice(where[0] * width, (where[-1] + 1) * width)]
        blocks[where] *= float(agrees(piece, sample_rate, series, float(np.median(blocks[where, 0]))))
    return blocks


def agrees(piece, sample_rate, series, level):
    """Whether an edge run (its audio `piece`, its fundamental's cap `level`) can be the tape's hum: its fundamental
    within `f0_tolerance` and its level within `EDGE_LEVEL_BELOW_DB` under to `EDGE_LEVEL_ABOVE_DB` over one hum
    measured elsewhere on the tape (`evidence`, `(fundamental, level[, seconds away])` entries, or a callable returning
    them). Hum and a held note on the mains lines are both a steady series that reaches an end of the span; only the
    tape's own hum tells them apart. No evidence, no hum."""
    f0, harmonics, evidence = series
    evidence = evidence() if callable(evidence) else evidence
    if not len(evidence):
        return False
    hz = peak_f0(piece, sample_rate, f0, harmonics)
    return any(_matches(hz, level, reference) for reference in evidence)


def f0_tolerance(ref_hz, seconds):
    """How far a run's fundamental may lie from a hum's measured `seconds` away: `EDGE_F0_TOLERANCE_HZ` plus the
    drift, `EDGE_DRIFT_HZ_PER_S` a second up to `EDGE_DRIFT_MAX_SHARE` of the fundamental."""
    return EDGE_F0_TOLERANCE_HZ + min(EDGE_DRIFT_MAX_SHARE * ref_hz, EDGE_DRIFT_HZ_PER_S * abs(seconds))


def _matches(hz, level, reference):
    """Whether a run's fundamental and level lie within the tolerances of one `(fundamental, level[, seconds away])`
    reference."""
    ref_hz, ref_level, seconds = (tuple(reference) + (0.0,))[:3]
    rise = 20.0 * np.log10(max(level, 1e-30) / max(ref_level, 1e-30))
    close = abs(hz - ref_hz) <= f0_tolerance(ref_hz, seconds)
    return bool(close and -EDGE_LEVEL_BELOW_DB <= rise <= EDGE_LEVEL_ABOVE_DB)


def harmonic_power(piece, sample_rate, candidates, low):
    """[len(candidates), len(low)]: the power at each candidate fundamental times each of `low`, on a Hann-windowed
    transform of `piece` zero-padded to `F0_RESOLUTION_HZ`."""
    piece = np.asarray(piece, dtype=np.float64)
    size = scipy.fft.next_fast_len(max(len(piece), int(np.ceil(sample_rate / F0_RESOLUTION_HZ))), real=True)
    power = np.abs(scipy.fft.rfft(piece * np.hanning(len(piece)), size)) ** 2
    index = np.clip(np.rint(np.outer(candidates, low) * size / sample_rate).astype(np.int64), 0, len(power) - 1)
    return power[index]


def _candidates(f0, limit):
    return f0 + np.arange(-limit, limit + 1e-9, 0.5 * F0_RESOLUTION_HZ)


def peak_f0(signal, sample_rate, f0, harmonics):
    """The fundamental within `TRACK_MAX_HZ` of `f0` whose low harmonics (up to `TRACK_HARMONICS`) carry the most
    power in the first `EVIDENCE_MAX_S` of `signal` (evidence is measured on that much audio), on a Hann-windowed
    transform zero-padded to `F0_RESOLUTION_HZ`."""
    low = np.asarray(harmonics, dtype=np.float64)
    low = low[low <= TRACK_HARMONICS] if (low <= TRACK_HARMONICS).any() else low[:1]
    candidates = _candidates(f0, TRACK_MAX_HZ)
    power = harmonic_power(signal[: int(EVIDENCE_MAX_S * sample_rate)], sample_rate, candidates, low)
    return float(candidates[int(np.argmax(power.sum(axis=1)))])


def _standing(power, floor):
    """[candidates, harmonics]: where the fundamental's power stands `BLOCK_LINE_DB` over its `floor` and each other
    harmonic's `BLOCK_SUPPORT_DB` over its own ([harmonics]). Strict, on a floor no lower than the smallest float: a
    zero power (digital silence in most of a block's quiet frames) never stands on a zero floor."""
    need = np.full(power.shape[1], BLOCK_SUPPORT_DB)
    need[0] = BLOCK_LINE_DB
    return power > 10.0 ** (need / 10.0) * np.maximum(floor, np.finfo(np.float64).tiny)


def _local_peaks(power):
    """[candidates, harmonics]: where each harmonic's power peaks over its neighbouring candidates (two candidates
    share a bin, so a plateau counts)."""
    peaks = np.zeros(power.shape, dtype=bool)
    peaks[1:-1] = (power[1:-1] >= power[:-2]) & (power[1:-1] >= power[2:])
    return peaks


def supported(power, floor, quiet=None):
    """[candidates]: the fundamental's line stands there and at least one more of the low harmonics peaks there
    and stands. The fundamental need not peak: a drifting line's chirp spectrum ripples over its top. With `quiet`
    ([candidates, harmonics], `quiet_power`) a line also stands where it does on it against its median over the
    candidates: a bass line fills `floor`, the whole block's median, but not the quiet frames."""
    standing = _standing(power, floor)
    if quiet is not None:
        standing |= _standing(quiet, np.median(quiet, axis=0))
    return standing[:, 0] & (standing[:, 1:] & _local_peaks(power)[:, 1:]).any(axis=1)


def quiet_power(block, sample_rate, candidates, low):
    """[candidates, len(low)]: per candidate harmonic, the `LINE_QUIET_PERCENTILE` percentile of its bin's power over
    the block's `LINE_QUIET_FRAME_S` Hann frames, or None when the block holds fewer than `LINE_QUIET_MIN_FRAMES` of them.
    Hum holds in every frame, a decaying bass note fills its bins only while it sounds."""
    frame = int(round(LINE_QUIET_FRAME_S * sample_rate))
    count = len(block) // frame
    if count < LINE_QUIET_MIN_FRAMES:
        return None
    pieces = np.asarray(block[: count * frame], dtype=np.float64).reshape(count, frame) * np.hanning(frame)
    power = np.abs(scipy.fft.rfft(pieces, axis=1)) ** 2
    index = np.clip(np.rint(np.outer(candidates, low) * frame / sample_rate).astype(np.int64), 0, power.shape[1] - 1)
    return np.percentile(power[:, index], LINE_QUIET_PERCENTILE, axis=0)


def tape_evidence(signal, sample_rate, nominal=None, persistence=None):
    """`(fundamental, level)` of the hum in a mono signal where it is unambiguous: the series shows in its quiet
    frames (`QUIET_PERCENTILE`), its fundamental stands there (`window_caps`) and it looks like hum, not a held note
    (`hum_like`); None otherwise. The level is the fundamental's quiet cap, on the scale an edge run's block caps
    read. `persistence(hz)`, when given, reads the persistence on more audio than `signal` (`_span_evidence`)."""
    signal = np.asarray(signal, dtype=np.float64)
    frame = int(round(FRAME_S * sample_rate))
    if len(signal) < frame:
        return None
    _freqs, _psd, f0, lines = _read(signal, sample_rate, nominal, QUIET_PERCENTILE)
    if not lines:
        return None
    harmonics = np.array([harmonic for harmonic, _peak in lines], dtype=np.float64)
    hz = peak_f0(signal, sample_rate, refine(lines, f0), harmonics)
    caps = window_caps(signal, sample_rate, hz, harmonics, frame_starts(len(signal), frame, frame // 2), frame)
    return (hz, float(caps[0])) if hum_like(signal, sample_rate, hz, harmonics, caps, persistence) else None


def hum_like(signal, sample_rate, hz, harmonics, caps, persistence=None):
    """Whether a standing series is hum rather than a held note: its fundamental and its `HUM_ODD_HARMONIC` stand in
    the quiet frames (`caps`) and its fundamental persists (`persistence(hz)`, by default `persists` on `signal`).
    Refused when in doubt."""
    odd = caps[harmonics == HUM_ODD_HARMONIC]
    if not (caps[0] > 0 and np.any(odd > 0)):
        return False
    return bool(persistence(hz) if persistence is not None else persists(signal, sample_rate, hz))


def persists(signal, sample_rate, hz):
    """Whether the fundamental persists in `signal` (`persistence_verdict` on `streamed_readings`)."""
    return persistence_verdict(*streamed_readings(lambda offset, size: signal[slice(offset, offset + size)], len(signal), sample_rate, hz))


def source_persists(source, span, channel, hz):
    """`persists` on one channel of the whole span in an open sound file, up to `PERSIST_MAX_S`, read in blocks."""

    def read(offset, size):
        source.seek(span.start + offset)
        return source.read(size, dtype="float32", always_2d=True)[:, channel]

    return persistence_verdict(*streamed_readings(read, span.end - span.start, source.samplerate, hz))


def streamed_readings(read, length, sample_rate, hz):
    """`(lines, broadband)` over the `PERSIST_FRAME_S` frames of the first `PERSIST_MAX_S` of `length` samples, read
    `PERSIST_BLOCK_FRAMES` frames at a time (`read(offset, size)`): lines [2, frames] holds the fundamental's and the
    `HUM_ODD_HARMONIC`'s level, broadband [frames] the programme's (`frame_readings`). Each block's supported
    fundamentals are read first (`block_table`); the blocks then take theirs outward from the middle, anchored on
    the blocks' consensus (`consensus_f0`), each within `BLOCK_DRIFT_HZ` of its neighbour's (`pick_f0`)."""
    frame = int(round(PERSIST_FRAME_S * sample_rate))
    count = min(length, int(PERSIST_MAX_S * sample_rate)) // frame
    spans = block_spans(count, frame)
    chosen = chosen_f0s([block_table(np.asarray(read(*span), dtype=np.float64), sample_rate, hz) for span in spans], hz)
    parts = [(np.zeros((2, 0)), np.zeros(0))]
    for index, span in enumerate(spans):
        block = np.asarray(read(*span), dtype=np.float64)
        parts.append(block_readings(block, sample_rate, chosen[index], frame))
    return np.concatenate([part[0] for part in parts], axis=1), np.concatenate([part[1] for part in parts])


def block_spans(count, frame):
    """`(offset, size)` of each `PERSIST_BLOCK_FRAMES` block over `count` frames of `frame` samples."""
    return [(first * frame, min(PERSIST_BLOCK_FRAMES, count - first) * frame) for first in range(0, count, PERSIST_BLOCK_FRAMES)]


def chosen_f0s(tables, hz):
    """{block index: `pick_f0` choice}: outward from the middle block, anchored on the blocks' consensus
    (`consensus_f0`), each within `BLOCK_DRIFT_HZ` of its neighbour's."""
    chosen = {None: consensus_f0(tables, hz)}
    for index, previous in middle_out(len(tables)):
        chosen[index] = pick_f0(tables[index], chosen[previous], BLOCK_DRIFT_HZ)
    return chosen


def block_readings(block, sample_rate, choice, frame):
    """`(lines, broadband)` of one block (`frame_readings`) at its fundamental `choice` (`pick_f0`): `(f0, None)`
    where none is supported shows no hum, its lines reading 0."""
    starts = np.arange(len(block) // frame) * frame
    if choice[1] is None:
        return np.zeros((2, len(starts))), broadband_levels(block, sample_rate, starts, frame, choice[0])
    return frame_readings(block, sample_rate, choice[1], starts, frame)


def middle_out(count):
    """`(index, neighbour)` pairs over `count` blocks: the middle one first (no neighbour), then outward both ways,
    each after the neighbour nearer the middle."""
    middle = count // 2
    order = [(middle, None)] if count else []
    order += [(index, index - 1) for index in range(middle + 1, count)]
    return order + [(index, index + 1) for index in range(middle - 1, -1, -1)]


def block_table(block, sample_rate, hz):
    """`(candidates, total)`: the candidates within `TRACK_MAX_HZ` of `hz` and the power their low lines carry on
    the whole block, -inf where the fundamental is not `supported` (its lines standing on `quiet_power` where the
    block is long enough for it, on the block's median power over the candidates where not)."""
    candidates = _candidates(hz, TRACK_MAX_HZ)
    low = np.arange(1.0, TRACK_HARMONICS + 1.0)
    power = harmonic_power(block, sample_rate, candidates, low)
    allowed = supported(power, np.median(power, axis=0), quiet_power(block, sample_rate, candidates, low))
    return candidates, np.where(allowed, power.sum(axis=1), -np.inf)


def pick_f0(table, choice, limit):
    """`(centre, f0)`: the supported candidate of `table` (`block_table`) within `limit` of the neighbour's
    `choice` (its f0, or its centre where it had none) carrying the most power; f0 None, and the centre handed on,
    where none is."""
    centre = choice[1] if choice[1] is not None else choice[0]
    candidates, total = table
    total = np.where(np.abs(candidates - centre) <= limit + 1e-9, total, -np.inf)
    if not np.isfinite(total).any():
        return centre, None
    best = float(candidates[int(np.argmax(total))])
    return best, best


def consensus_f0(tables, hz):
    """`(hz, f0)`: the lower median of the blocks' own fundamentals (an even count does not take the midpoint of two
    fundamentals, which no block supports) (each block's best supported candidate within
    `TRACK_MAX_HZ`), so a note held in one block does not anchor the others; f0 None where no block has one."""
    own = [table[0][int(np.argmax(table[1]))] for table in tables if np.isfinite(table[1]).any()]
    return (hz, float(np.sort(own)[(len(own) - 1) // 2])) if own else (hz, None)


def block_f0(block, sample_rate, hz, limit=TRACK_MAX_HZ):
    """The block's own fundamental within `limit` of `hz` (`block_table`, `pick_f0`); None when none is supported.
    A tape's speed drift then does not move the hum off the frequency its frames are read at, and a partial of a
    louder note does not take the block."""
    return pick_f0(block_table(block, sample_rate, hz), (hz, hz), limit)[1]


def frame_readings(signal, sample_rate, hz, starts, frame):
    """`(lines [2, len(starts)], broadband [len(starts)])`: the fundamental's and the `HUM_ODD_HARMONIC`'s level and
    the broadband level (`broadband_levels`) in each frame."""
    lines = np.stack([line_levels_each(signal, sample_rate, hz * k, starts, frame) for k in (1, HUM_ODD_HARMONIC)])
    return lines, broadband_levels(signal, sample_rate, starts, frame, hz)


def persistence_verdict(lines, broadband):
    """Whether the fundamental's level (`lines[0]`) stays within `PERSIST_DROP_DB` of its median in all but
    `PERSIST_PERCENTILE` percent of the frames, and the fundamental and the `HUM_ODD_HARMONIC` (`lines[1]`) do not both
    follow the programme's broadband level (`follows_programme`): hum holds through the programme and its pauses, a
    note rises, decays and rides the programme on every partial. Fewer than two frames read no hum."""
    levels = lines[0]
    steady = len(levels) >= 2 and float(np.median(levels)) > 0.0
    if not steady:
        return False
    if np.percentile(levels, PERSIST_PERCENTILE) < 10.0 ** (-PERSIST_DROP_DB / 20.0) * np.median(levels):
        return False
    return not all(follows_programme(line, broadband) for line in lines)


def broadband_levels(signal, sample_rate, starts, frame, hz=None):
    """Each Hann-windowed frame's RMS level above `BROADBAND_LOW_HZ` ([len(starts)]), the bins within
    `MAINS_GUARD_HZ` of a harmonic of `hz` left out, read one frame at a time."""
    window = scipy.signal.get_window("hann", frame, fftbins=False)
    freqs = np.fft.rfftfreq(frame, 1.0 / sample_rate)
    keep = freqs >= BROADBAND_LOW_HZ
    if hz:
        keep &= np.abs(freqs - hz * np.rint(freqs / hz)) > MAINS_GUARD_HZ
    return np.array([np.sqrt(np.mean(np.abs(np.fft.rfft(signal[slice(start, start + frame)] * window)[keep]) ** 2)) for start in starts])


def follows_programme(line, broadband):
    """Whether the line's level follows the broadband level: at least `COUPLING_MIN_FRAMES` frames, the broadband
    level spans `COUPLING_MIN_RANGE_DB` or more and the two levels' correlation in dB exceeds `COUPLING_MAX_R`."""
    if len(line) < COUPLING_MIN_FRAMES:
        return False
    line_db = 20.0 * np.log10(np.maximum(line, 1e-30))
    broad_db = 20.0 * np.log10(np.maximum(broadband, 1e-30))
    if np.ptp(broad_db) < COUPLING_MIN_RANGE_DB or np.ptp(line_db) <= 0.0:
        return False
    return bool(np.corrcoef(line_db, broad_db)[0, 1] > COUPLING_MAX_R)


def line_levels_each(signal, sample_rate, hz, starts, frame):
    """The Hann-windowed amplitude at `hz` in each frame ([len(starts)])."""
    window = scipy.signal.get_window("hann", frame, fftbins=False)
    carrier = np.exp(-2j * np.pi * hz * np.arange(frame) / sample_rate) * window
    pieces = np.stack([signal[slice(start, start + frame)] for start in starts])
    return 2.0 * np.abs(pieces @ carrier) / np.sum(window)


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
    with np.errstate(invalid="ignore"):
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
    notch = _scanner_notch_hz(strategy)
    return MAINS_FUNDAMENTAL_BY_HARMONIC.get(notch, notch) or None


def _estimator(strategy, evidence=None):
    """`defect_span_apply.patch`'s estimate for one hum span's channel (the span it is given names that channel
    alone); `evidence` is the tape's (`TapeEvidence`), read near the span on its channel when an edge run asks."""

    def estimate(signal, start, end, sample_rate, span):
        near = [] if evidence is None else (lambda: evidence.near(span, span.channels[0]))
        return estimate_hum(signal[start:end], sample_rate, _nominal(span, strategy), near)

    return estimate


class TapeEvidence:
    """The tape's hum on its hum spans, read on demand (`near`) and each span once (`readings`): `(fundamental,
    level)` per channel where it is unambiguous (`tape_evidence`), on at most `EVIDENCE_MAX_S` from the span's
    middle. A lock per span keeps a pool's estimates from reading one span twice without making them wait on each
    other's reads; the locks are dropped when the object is pickled and made again when it is loaded."""

    def __init__(self, source_wav, found, strategy):
        self.source_wav, self.found, self.strategy = source_wav, list(found), strategy
        self.cache = {}
        self.rate = None
        self._make_locks()

    def _make_locks(self):
        """The guard of the per-span lock table and the (empty) table."""
        self.lock = threading.Lock()
        self.span_locks = {}

    def __getstate__(self):
        """The state without the locks; the cache copied under the guard, which every insert holds, so pickling
        while another thread reads a span does not see the cache change size."""
        with self.lock:
            state = dict(self.__dict__, cache=dict(self.cache))
        del state["lock"], state["span_locks"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._make_locks()

    def near(self, span, channel):
        """`(fundamental, level, seconds away)` of the nearest hum on `channel` either side of `span`, read on at most
        `EVIDENCE_MAX_SPANS // 2` spans a side; spans overlapping `span` in time, on any channel, are left out."""
        rate = self.sample_rate()
        return [entry for side in _sides(self.found, span) if (entry := self._nearest(side, span, channel, rate))]

    def sample_rate(self):
        """The source's sample rate, read once."""
        if self.rate is None:
            self.rate = sf.info(str(self.source_wav)).samplerate
        return self.rate

    def _nearest(self, side, span, channel, rate):
        """The first entry on `channel` among one side's spans, nearest first; None when none shows hum."""
        for other in side[: EVIDENCE_MAX_SPANS // 2]:
            reading = self.readings(other).get(channel)
            if reading is not None:
                return (*reading, abs(_middle(other) - _middle(span)) / rate)
        return None

    def readings(self, span):
        """`{channel: (fundamental, level)}` of one span's hum, read once under that span's own lock."""
        key = (span.start, span.end, span.channels)
        with self.lock:
            span_lock = self.span_locks.setdefault(key, threading.Lock())
        with span_lock:
            if key not in self.cache:
                with sf.SoundFile(str(self.source_wav)) as source:
                    reading = _span_evidence(source, span, self.strategy)
                with self.lock:
                    self.cache[key] = reading
            return self.cache[key]


def _middle(span):
    """The span's middle sample."""
    return 0.5 * (span.start + span.end)


def _sides(found, span):
    """(before, after): the spans of `found` wholly before and wholly after `span`, nearest first."""
    before = sorted((other for other in found if other.end <= span.start), key=lambda other: -other.end)
    after = sorted((other for other in found if other.start >= span.end), key=lambda other: other.start)
    return before, after


def file_evidence(source_wav, found, strategy):
    """The tape's hum evidence over the hum spans `found` (`TapeEvidence`), read on demand."""
    return TapeEvidence(source_wav, found, strategy)


def _span_evidence(source, span, strategy):
    """`{channel: (fundamental, level)}` of one span's hum where `tape_evidence` reads it: the fundamental and the
    level on `EVIDENCE_MAX_S` from the span's middle, the persistence on the whole span (`source_persists`)."""
    length = min(span.end - span.start, int(EVIDENCE_MAX_S * source.samplerate))
    source.seek(span.start + (span.end - span.start - length) // 2)
    audio = source.read(length, dtype="float64", always_2d=True)
    nominal = _nominal(span, strategy)
    readings = {
        channel: tape_evidence(audio[:, channel], source.samplerate, nominal, lambda hz, ch=channel: source_persists(source, span, ch, hz))
        for channel in span.channels
    }
    return {channel: reading for channel, reading in readings.items() if reading is not None}


def merged(found):
    """Fit overlapping events once per channel. Only identical runs can share a multichannel patch."""
    runs = {}
    for span in found:
        for channel in span.channels:
            _extend_run(runs.setdefault(channel, []), replace(span, channels=(channel,)))
    ordered = sorted((span for channel_runs in runs.values() for span in channel_runs), key=lambda s: (s.start, s.end, s.channels))
    return _combine_channels(ordered)


def _extend_run(runs, span):
    """Join overlaps on one channel, keeping the first event's fundamental and the largest severity."""
    if runs and span.start < runs[-1].end:
        last = runs[-1]
        runs[-1] = replace(last, end=max(last.end, span.end), severity=max(last.severity, span.severity))
    else:
        runs.append(span)


def _combine_channels(ordered):
    """Keep simultaneous channels together for the tape evidence reader when their metadata also agrees."""
    joined = []
    for span in ordered:
        if joined and replace(span, channels=joined[-1].channels) == joined[-1]:
            joined[-1] = replace(span, channels=joined[-1].channels + span.channels)
        else:
            joined.append(span)
    return joined


def apply_when_needed(source_wav, audio_dir, strategy=None):
    """Subtracts the mains hum in the defect map's hum spans; returns the new path, or the input untouched."""
    if not TWO_PASS_HUM_SUBTRACT:
        return source_wav
    from . import verified_repair

    if verified_repair.skip_engine_repairs(strategy):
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
    changed = defect_span_apply.patch(source_wav, target, found, _estimator(strategy, file_evidence(source_wav, found, strategy)), 0)
    if not changed:
        target.unlink(missing_ok=True)
        log_msg(f"    [Hum Subtract] Skipped: no mains line stands out in {len(found)} span(s).")
        return source_wav
    log_msg(f"    [Hum Subtract] Subtracted the hum in {changed} of {len(found)} span(s).")
    return target
