"""Pop removal for the modes that opt in: detection on a prediction residual, autoregressive fill.

The calibrated fixture set showed the impulse tools in the chain doing almost nothing to pops
the size a tape carries, in the noise a tape carries them in. Measured inside the damaged
samples of crackle drawn at eight pops a second, 6-16 dB under the programme, with real tape
noise 15 dB down: cathar's `decrackle` recovers +1.7 dB at any sensitivity, its `declick`
+0.3 to +1.5 before its threshold starts costing undamaged speech 7 dB, and FFmpeg's
`adeclick` takes minutes per fixture at the settings that would do more.

This stage does the classic thing, in numpy. A short autoregressive model is fitted to each
block of the signal; a pop is where the model's prediction residual stands far above the
block's own robust scale, since a pop is exactly what a short predictor cannot foresee and
a speech onset is not. Each detected span, with a few guard samples either side, is refilled
by least-squares autoregressive interpolation on a model fitted to the audio around it --
Janssen's method, one pass. Measured at the true pop positions of the calibrated crackle
class it repairs +5.5 dB against `decrackle`'s +1.7, detects 98% of the pops, and on
undamaged speech introduces a change 40 dB under the programme. It runs before `decrackle`,
which then handles the fine residue it was built for, and it is gated on the same click
detection.

On real tape the threshold alone fires far more often than on the fixtures' synthetic voice.
The shipped renders of the four local interviews (2026-10-09) logged 3.9 to 24.2 refilled
spans a second over both channels, against the 4 a second the calibrated class allowed, on
sources the harness reads as free of clicks. Re-rendered on CPU (2026-10-11), SOTI's and
Vaccin's spans are single-sample residual outliers in loud frames (median at the 80th and
71st percentile frame level), 98% of them no more than 1 dB over the waveform's own peak
within 10 ms and 79-80% within 15 ms of another span: the heavy-tailed residual of speech,
not clicks.
They lift no quiet frame and change the audio 31.5-32.7 dB under the programme. The
prominence guard (`apl_depop_min_prominence_db`, off by default) refills a span only when its
peak residual stands that far above every other residual within 5 ms either side; at 6 dB it
keeps +4.35 of the +4.67 dB of repair inside the crackle fixtures' pops and refills 0.50
spans a second per channel on SOTI and 1.38 on Vaccin (6.32 and 12.11 without it).
"""

from collections import deque
from pathlib import Path

import numpy as np
import scipy.linalg
import scipy.signal

try:
    import soundfile as sf
except ImportError:
    sf = None

from . import wav_blocks
from .hygiene import atomic_target
from .memory_guard import reraise_unrecoverable
from .stage_names import stage_output
from .utils import log_msg
from .wav_rf64 import sf_format

# Model order, detection block, and the span limits. A tape's pops are a few samples to a
# couple of milliseconds; anything longer than MAX_SPAN_SAMPLES is not a pop and is left to
# the dropout stage. Spans closer than MERGE_SAMPLES are one pop with a tail.
AR_ORDER = 24
BLOCK_SAMPLES = 8192
CONTEXT_SAMPLES = 4096
GUARD_SAMPLES = 3
MERGE_SAMPLES = 8
MAX_SPAN_SAMPLES = 160
# Residual outliers this many robust scales out are pops. 7 was chosen on the calibrated
# crackle class: 5 repairs +4.6 dB and touches 312 spans of undamaged speech per 15 s,
# 7 repairs +5.5 dB and touches 61, 8 starts missing pops.
DEFAULT_THRESHOLD = 7.0
# A pop stands alone. A drum hit's onset is followed by more outliers as it rings and by the
# next hit a beat later, and without this rule the stage refilled the onsets of the
# calibrated music-led classes, changing them 17 dB under the programme; with it, 34 dB
# under on music with speech and untouched on music alone, and the crackle repair is intact.
ISOLATION_WINDOW_SAMPLES = 1323
ISOLATION_MAX_DENSITY = 0.01
# The prominence guard's window (`apl_depop_min_prominence_db`, off at 0): 5 ms either side
# of the span. A click is one impulse and its residual stands alone; the residual of speech
# that trips the threshold comes in clusters. A 10 ms window refused more of both: at 6 dB
# the crackle fixtures kept +3.88 dB of repair against +4.35 at 5 ms, for 0.19 spans/s per
# channel on SOTI against 0.50.
PROMINENCE_WINDOW_SAMPLES = 220
# `depop` streams (a four-hour tape's float64 residual, scale and copies peaked near 30 GB in memory). The decisions
# are read on windows of `DECISION_CHUNK` core samples with `WINDOW_MARGIN` either side, on the residual's own block
# grid, so every reading a span of the core needs (its merge, the isolation and prominence windows, the guard) is the
# whole signal's. A span longer than the margin can read differently there, but it is far over `MAX_SPAN_SAMPLES` both
# ways and never refilled. The refills then run in order on a buffer carried from one `REPAIR_CHUNK` to the next, which
# holds `REPAIR_BEHIND` samples before a chunk (an earlier refill a later one's context reads) and `REPAIR_AHEAD`
# after it (the context of a span starting at its end). The output is the whole-signal `remove_pops`'s, byte for byte.
DECISION_CHUNK = 64 * BLOCK_SAMPLES
WINDOW_MARGIN = BLOCK_SAMPLES
REPAIR_CHUNK = DECISION_CHUNK
REPAIR_BEHIND = CONTEXT_SAMPLES + AR_ORDER
REPAIR_AHEAD = CONTEXT_SAMPLES + AR_ORDER + MAX_SPAN_SAMPLES + 2 * GUARD_SAMPLES


def _ar_coefficients(samples, order):
    """Prediction coefficients [1, a1..ap] by the autocorrelation method (Levinson-Durbin)."""
    # Only the lags the model needs, each a dot product: the full correlation is quadratic
    # in the block and computes thousands of lags that are thrown away.
    count = len(samples)
    autocorrelation = np.array([np.dot(samples[: count - lag], samples[lag:]) for lag in range(order + 1)])
    autocorrelation[0] += 1e-9 * autocorrelation[0] + 1e-12
    tail = scipy.linalg.solve_toeplitz(autocorrelation[:order], -autocorrelation[1:])
    return np.concatenate(([1.0], tail))


def _residual(samples, pad=0):
    """The prediction residual of a mono signal, block by block, and each sample's block scale.

    A block too short or too quiet to model keeps a zero residual and an infinite scale, so
    nothing in it reads as an outlier. With `pad`, the first `pad` samples are the history
    ahead of a window that starts on the block grid (`_window_decisions`): the blocks start
    after them and the readings cover the rest, as the whole signal's blocks read there.
    """
    residual = np.zeros(len(samples) - pad)
    scale = np.full(len(samples) - pad, np.inf)
    for start in range(pad, len(samples), BLOCK_SAMPLES):
        stop = min(start + BLOCK_SAMPLES, len(samples))
        low = max(0, start - AR_ORDER)
        block = samples[low:stop].astype(np.float64)
        if len(block) < 4 * AR_ORDER or float(np.max(np.abs(block))) < 1e-6:
            continue
        skip = stop - low - (stop - start)
        cells = slice(start - pad, stop - pad)
        residual[cells] = scipy.signal.lfilter(_ar_coefficients(block, AR_ORDER), [1.0], block)[skip:]
        block_residual = residual[cells]
        scale[cells] = 1.4826 * float(np.median(np.abs(block_residual - np.median(block_residual)))) + 1e-9
    return residual, scale


def detect_pops(samples, threshold=DEFAULT_THRESHOLD):
    """Sample mask of the pops in a mono signal: prediction residual outliers, block by block."""
    residual, scale = _residual(samples)
    return np.abs(residual) > threshold * scale


def _spans(mask):
    """Contiguous true runs of a mask as (start, stop) pairs."""
    if mask.size == 0:
        return []
    edges = np.flatnonzero(np.diff(mask.astype(np.int8)))
    bounds = np.concatenate(([0], edges + 1, [len(mask)]))
    return [(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:]) if mask[a]]


def _merged(spans, gap):
    """Joins spans closer than `gap` samples: a pop and its tail are one repair."""
    merged = []
    for start, stop in spans:
        if merged and start - merged[-1][1] <= gap:
            merged[-1] = (merged[-1][0], stop)
        else:
            merged.append((start, stop))
    return merged


def _interpolate(samples, start, stop, coefficients):
    """Refills samples[start:stop] by least-squares autoregressive interpolation, in place."""
    order = len(coefficients) - 1
    low, high = start - order, stop + order
    if low < 0 or high > len(samples):
        return False
    segment = samples[low:high].astype(np.float64)
    length, missing = high - low, stop - start
    rows = length - order
    equations = np.zeros((rows, length))
    for row in range(rows):
        row_end = row + order + 1
        equations[row, row:row_end] = coefficients[::-1]
    unknown = np.arange(start - low, stop - low)
    known = np.setdiff1d(np.arange(length), unknown)
    on_unknown, on_known = equations[:, unknown], equations[:, known]
    normal = on_unknown.T @ on_unknown + 1e-9 * np.eye(missing)
    segment[unknown] = np.linalg.solve(normal, -on_unknown.T @ (on_known @ segment[known]))
    samples[start:stop] = segment[unknown]
    return True


def _repair_span(samples, start, stop):
    """Fits a model to the audio around one span and refills it; False when it cannot."""
    low, high = max(0, start - CONTEXT_SAMPLES), min(len(samples), stop + CONTEXT_SAMPLES)
    context = np.concatenate([samples[low:start], samples[stop:high]])
    if len(context) < 4 * AR_ORDER:
        return False
    try:
        return _interpolate(samples, start, stop, _ar_coefficients(context, AR_ORDER))
    except (np.linalg.LinAlgError, ValueError):
        return False


def _isolated(mask, start, stop):
    """Whether a span stands alone: few other outliers within the window either side of it."""
    low, high = max(0, start - ISOLATION_WINDOW_SAMPLES), min(len(mask), stop + ISOLATION_WINDOW_SAMPLES)
    around = np.concatenate([mask[low:start], mask[stop:high]])
    return around.size == 0 or float(around.mean()) <= ISOLATION_MAX_DENSITY


def _prominent(residual, start, stop, min_prominence_db):
    """Whether a span's peak residual stands `min_prominence_db` over every other residual within the window.

    Always true with the guard off (0 dB or less), so the stage then refills what it always did.
    """
    if min_prominence_db <= 0.0:
        return True
    low, high = max(0, start - PROMINENCE_WINDOW_SAMPLES), min(len(residual), stop + PROMINENCE_WINDOW_SAMPLES)
    around = np.abs(np.concatenate([residual[low:start], residual[stop:high]]))
    peak = float(np.max(np.abs(residual[start:stop])))
    return around.size == 0 or peak >= float(np.max(around)) * 10.0 ** (min_prominence_db / 20.0)


def _refillable(residual, start, stop, min_prominence_db):
    """A guarded span short enough to be a pop and, with the guard on, prominent enough to be one."""
    return stop - start <= MAX_SPAN_SAMPLES and _prominent(residual, start, stop, min_prominence_db)


def remove_pops(samples, threshold=DEFAULT_THRESHOLD, min_prominence_db=0.0):
    """Returns (repaired mono signal, number of spans repaired)."""
    repaired = samples.astype(np.float64).copy()
    residual, scale = _residual(repaired)
    mask = np.abs(residual) > threshold * scale
    count = 0
    for start, stop, _merged_start in _attempts(mask, residual, len(repaired), min_prominence_db):
        if _repair_span(repaired, start, stop):
            count += 1
    return repaired.astype(np.float32), count


def _attempts(mask, residual, length, min_prominence_db):
    """The guarded spans `remove_pops` would try to refill, in order, as `(start, stop, merged_start)`.

    `length` is the signal's length, the guard's clamp.
    """
    attempts = []
    for start, stop in _merged(_spans(mask), MERGE_SAMPLES):
        if not _isolated(mask, start, stop):
            continue
        low, high = max(0, start - GUARD_SAMPLES), min(length, stop + GUARD_SAMPLES)
        if _refillable(residual, low, high, min_prominence_db):
            attempts.append((low, high, start))
    return attempts


def _guard_note(min_prominence_db):
    """The log's note on the prominence guard: nothing when it is off, so the line reads as it always did."""
    return f" (prominence guard {min_prominence_db:g} dB)" if min_prominence_db > 0.0 else ""


def _window_attempts(reader, core, threshold, min_prominence_db):
    """Per channel, the attempts (absolute `(start, stop)`) whose merged span starts inside `core`."""
    first, last = max(0, core[0] - WINDOW_MARGIN), min(reader.frames, core[1] + WINDOW_MARGIN)
    pad = min(first, AR_ORDER)
    rows = wav_blocks.read_rows(reader, first - pad, last)
    found = []
    for channel in range(rows.shape[1]):
        residual, scale = _residual(rows[:, channel].astype(np.float64), pad)
        mask = np.abs(residual) > threshold * scale
        spans = _attempts(mask, residual, len(mask), min_prominence_db)
        found.append([(first + start, first + stop) for start, stop, merged in spans if core[0] <= first + merged < core[1]])
    return found


def _all_attempts(reader, threshold, min_prominence_db):
    """Each channel's attempts over the whole file, in order, as a queue."""
    attempts = [deque() for _ in range(reader.channels)]
    for start in range(0, reader.frames, DECISION_CHUNK):
        core = (start, min(reader.frames, start + DECISION_CHUNK))
        for queue, found in zip(attempts, _window_attempts(reader, core, threshold, min_prominence_db)):
            queue.extend(found)
    return attempts


def _extended(reader, buffer, low, high):
    """The per-channel float64 buffer from `low` read on to `high` from the file's original samples."""
    end = low + len(buffer[0])
    if high <= end:
        return buffer
    rows = wav_blocks.read_rows(reader, end, high)
    return [np.concatenate([channel, rows[:, index].astype(np.float64)]) for index, channel in enumerate(buffer)]


def _repair_owned(samples, low, pending, last):
    """Refills, in order, the pending spans starting before `last`, in a buffer starting at `low`; returns the count."""
    count = 0
    while pending and pending[0][0] < last:
        start, stop = pending.popleft()
        count += int(_repair_span(samples, start - low, stop - low))
    return count


def _repair_stream(reader, writer, attempts):
    """Every channel's attempts refilled, chunk by chunk, into `writer`; returns how many spans were refilled."""
    count, state = 0, ([np.zeros(0) for _ in range(reader.channels)], 0)
    for first in range(0, reader.frames, REPAIR_CHUNK):
        refilled, state = _repair_chunk(reader, writer, attempts, state, (first, min(reader.frames, first + REPAIR_CHUNK)))
        count += refilled
    return count


def _repair_chunk(reader, writer, attempts, state, chunk):
    """One chunk's refills on the carried `(buffer, low)`, its samples written; returns the count and the next state."""
    buffer, low = state
    first, last = chunk
    buffer = _extended(reader, buffer, low, min(reader.frames, last + REPAIR_AHEAD))
    count = sum(_repair_owned(channel, low, pending, last) for channel, pending in zip(buffer, attempts))
    rows = slice(first - low, last - low)
    writer.write(np.stack([channel[rows] for channel in buffer], axis=1).astype(np.float32))
    keep = max(0, last - REPAIR_BEHIND)
    return count, ([channel[slice(keep - low, None)] for channel in buffer], keep)


def _depop_file(input_wav, target, threshold, min_prominence_db):
    """Streams `input_wav` through the stage into `target`; returns the number of spans refilled."""
    with sf.SoundFile(str(input_wav)) as reader, atomic_target(target) as partial:
        attempts = _all_attempts(reader, threshold, min_prominence_db)
        with sf.SoundFile(
            str(partial), "w", reader.samplerate, reader.channels, "FLOAT", format=sf_format(reader.frames, reader.channels)
        ) as writer:
            return _repair_stream(reader, writer, attempts)


def depop(input_wav, output_dir, threshold=DEFAULT_THRESHOLD, total_duration=None, min_prominence_db=0.0):
    """Removes pops from a WAV, channel by channel; returns the output path or None.

    `total_duration` is accepted for the repair runner's uniform stage signature and unused.
    `min_prominence_db` is the prominence guard (`apl_depop_min_prominence_db`); 0 is off.
    The file streams (see `DECISION_CHUNK`); its output is `remove_pops` on each whole channel, byte for byte.
    """
    del total_duration
    if sf is None or threshold <= 0.0:
        return None
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = stage_output(output_dir, "depopped", input_wav)
    try:
        total = _depop_file(input_wav, target, threshold, min_prominence_db)
    except (OSError, RuntimeError, ValueError) as exc:
        reraise_unrecoverable(exc)
        log_msg(f"    [Repair] depop skipped after failure: {exc}", level="WARNING")
        return None
    except MemoryError as exc:
        reraise_unrecoverable(exc)
        # A capture the host cannot hold is left unrepaired rather than ending the restoration.
        log_msg("    [Repair] depop skipped: not enough memory for this capture.", level="WARNING")
        return None
    log_msg(f"    [Repair] Refilled {total} pop spans{_guard_note(min_prominence_db)}.")
    return target
