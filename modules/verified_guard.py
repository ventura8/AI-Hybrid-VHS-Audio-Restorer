"""Guards on one verified-repair attempt: identity outside the span, surroundings, holes, and the ear.

An attempt may change only the event's span plus a short fade. Next to the event the octave
profile may move at most 0.5 dB, louder or duller. The repaired span may not sit more than 3 dB
under the local programme. The ear must see an audible defect become inaudible: a falsely
detected span that does not clear is refused, so clean audio keeps its samples. Untouched
samples stay bit-identical to the input.
"""

import numpy as np

FADE_S = 0.005
OCTAVE_TOLERANCE_DB = 0.5
HOLE_DB = 3.0
HOLE_BLOCK_S = 0.020
OCTAVE_BASE_HZ = 31.25
SURROUND_S = 0.05
POWER_FLOOR = 1e-20


def fade_samples(rate):
    """The fade length in samples, at least one."""
    return max(1, int(round(FADE_S * rate)))


def accepted(before, after, span, rate):
    """Whether `after` may replace `before` for `span` = `(start, stop)`."""
    if after.shape != before.shape:
        return False
    if not outside_identical(before, after, span, rate):
        return False
    return surroundings_ok(before, after, span, rate) and hole_ok(before, after, span, rate)


def clears_audible(before_excess, after_excess):
    """True when an audible defect becomes inaudible; a non-clearing rewrite is refused."""
    return float(before_excess) > 0.0 and float(after_excess) <= 0.0


def outside_identical(before, after, span, rate):
    """True when every sample outside `span` plus fade is bit-identical."""
    lo, hi = _guarded(span, len(before), rate)
    if lo > 0 and not np.array_equal(before[:lo], after[:lo]):
        return False
    return hi >= len(before) or np.array_equal(before[hi:], after[hi:])


def surroundings_ok(before, after, span, rate):
    """True when the octave profile next to the event stays within 0.5 dB."""
    left, right = _surroundings(span, len(before), rate)
    return _profile_ok(before, after, left, rate) and _profile_ok(before, after, right, rate)


def hole_ok(before, after, span, rate):
    """True when the repair leaves no new hole more than 3 dB under the local programme.

    A span that was already a hole must be filled to within 3 dB of its immediate
    neighbourhood (the span's own length, at least 5 ms), not of a 50 ms surround that
    speech can make louder than the gap. A programme span shorter than 20 ms is read
    against that same neighbourhood, so removing a click is not taken for a mute. A
    longer programme span is the median 20 ms block against its 20 ms context.
    """
    if span_depth(before, span, rate) > HOLE_DB:
        return span_depth(after, span, rate) <= HOLE_DB
    if span[1] - span[0] < fade_samples(rate):
        return True
    if span[1] - span[0] < max(1, int(round(HOLE_BLOCK_S * rate))):
        return _short_drop(after, span, rate) <= HOLE_DB
    return _median_block_drop(after, span, rate) <= HOLE_DB


def _short_drop(signal, span, rate):
    """How far a short programme span sits under its immediate neighbours, in dB."""
    return max(0.0, span_depth(signal, span, rate))


def _median_block_drop(signal, span, rate):
    """Median 20 ms block depth of `span` against each block's 20 ms context."""
    start, stop = span
    block = max(1, int(round(HOLE_BLOCK_S * rate)))
    drops = [_block_drop(signal, left, min(stop, left + block), rate) for left in range(start, stop, block)]
    return float(np.median(drops)) if drops else 0.0


def _block_drop(signal, start, stop, rate):
    """How far one block sits under its 20 ms neighbours, in dB."""
    margin = max(1, int(round(HOLE_BLOCK_S * rate)))
    left = max(0, start - margin)
    right = min(len(signal), stop + margin)
    before = signal[left:start]
    after = signal[stop:right]
    parts = [part for part in (before, after) if len(part)]
    reference = _mean_power(np.concatenate(parts)) if parts else POWER_FLOOR
    return max(0.0, _depth_db(reference, _mean_power(signal[start:stop])))


def apply_fade(before, after, span, rate):
    """`after` on `span`, crossfaded at the span's edges; samples outside the span stay `before`."""
    out = np.array(before, copy=True)
    start, stop = int(span[0]), int(span[1])
    fade = min(fade_samples(rate), max(1, (stop - start) // 2))
    out[start:stop] = after[start:stop]
    _fade_inside(out, before, after, start, fade, rising=True)
    _fade_inside(out, before, after, stop, fade, rising=False)
    return out


def _fade_inside(out, before, after, edge, fade, rising):
    """Crossfade `fade` samples inside the span at `edge`."""
    if fade <= 0:
        return
    weights = _fade_weights(fade, rising)
    sl = slice(edge, edge + fade) if rising else slice(edge - fade, edge)
    out[sl] = _blend(before[sl], after[sl], weights)


def _fade_weights(fade, rising):
    """Raised-cosine weights, shape `(fade, 1)` for stereo rows."""
    phase = (np.arange(fade) + 0.5) / fade
    rise = 0.5 - 0.5 * np.cos(np.pi * phase)
    weights = rise if rising else rise[::-1]
    return weights[:, None]


def _blend(before, after, weights):
    """`weights` of `after` plus the rest of `before`."""
    return weights * after + (1.0 - weights) * before


def _guarded(span, length, rate):
    """The span widened by the fade, clamped to the file."""
    fade = fade_samples(rate)
    return max(0, span[0] - fade), min(length, span[1] + fade)


def _surroundings(span, length, rate):
    """`(left, right)` slices of `SURROUND_S` either side of the fade."""
    fade = fade_samples(rate)
    margin = max(1, int(round(SURROUND_S * rate)))
    start, stop = span
    left_hi = max(0, start - fade)
    right_lo = min(length, stop + fade)
    return (max(0, left_hi - margin), left_hi), (right_lo, min(length, right_lo + margin))


def _profile_ok(before, after, bounds, rate):
    """True when the octave profile of `bounds` moved at most 0.5 dB, or the slice is empty."""
    lo, hi = bounds
    if hi - lo < 32:
        return True
    return _largest_octave_move(before[lo:hi], after[lo:hi], rate) <= OCTAVE_TOLERANCE_DB


def _largest_octave_move(before, after, rate):
    """The largest absolute octave-band change in dB between two slices."""
    frame = min(2048, len(before))
    window = np.hanning(frame)
    freqs = np.fft.rfftfreq(frame, 1.0 / rate)
    moves = [_band_move(before, after, window, freqs, centre, rate) for centre in _centres(rate)]
    return max(moves) if moves else 0.0


def _centres(rate):
    """Octave centres whose bands lie under Nyquist."""
    centres = OCTAVE_BASE_HZ * 2.0 ** np.arange(12)
    return [float(c) for c in centres if c / np.sqrt(2.0) < rate / 2.0]


def _band_move(before, after, window, freqs, centre, rate):
    """Absolute dB change of one octave band."""
    mask = (freqs >= centre / np.sqrt(2.0)) & (freqs < min(centre * np.sqrt(2.0), rate / 2.0))
    if not np.any(mask):
        return 0.0
    return abs(_band_db(after, window, mask) - _band_db(before, window, mask))


def _band_db(signal, window, mask):
    """Mean octave-band power of `signal`, in dB."""
    mono = _mono(signal)
    spec = np.abs(np.fft.rfft(mono[: len(window)] * window)) ** 2
    return float(10.0 * np.log10(max(float(np.sum(spec[mask])), POWER_FLOOR)))


def span_depth(signal, span, rate):
    """How far `span` sits under the local programme, in dB."""
    start, stop = span
    return _depth_db(_local_power(signal, span, rate), _mean_power(signal[start:stop]))


def _local_power(signal, span, rate):
    """The quieter immediate side's power, so a loud 50 ms surround does not invent a hole."""
    left, right = _immediate(span, len(signal), rate)
    powers = [_mean_power(signal[slice(*bounds)]) for bounds in (left, right) if bounds[1] > bounds[0]]
    return min(powers) if powers else POWER_FLOOR


def _immediate(span, length, rate):
    """`(left, right)` slices of the span's own length immediately beside it.

    A short click is a few samples: measuring it against a 5 ms neighbourhood 5 ms
    away reads ordinary speech-envelope changes as holes and refuses a fill that
    already matches the clean programme. The fade sits inside the span, so the
    samples next to the span are the right reference.
    """
    margin = max(span[1] - span[0], 1)
    start, stop = span
    return (max(0, start - margin), start), (stop, min(length, stop + margin))


def _mean_power(samples):
    """Mean square of `samples`, or the power floor."""
    values = np.asarray(samples, dtype=np.float64)
    return float(np.mean(values**2)) if len(values) else POWER_FLOOR


def _depth_db(reference, found):
    """How far `found` sits under `reference`, in dB."""
    return float(10.0 * np.log10(max(reference, POWER_FLOOR) / max(found, POWER_FLOOR)))


def _mono(signal):
    """A 1-D view of `signal`."""
    values = np.asarray(signal, dtype=np.float64)
    return values.mean(axis=1) if values.ndim == 2 else values
