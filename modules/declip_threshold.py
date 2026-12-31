"""The threshold and method of cathar's declip (`cathar_declip_threshold_mode`, `cathar_declip_method`).

cathar 0.8.0's `declip --method spade` is A-SPADE (its `--help`: "A-SPADE sparse Gabor reconstruction"); only `-t`
and `--method` are settable, not its sparsity step s, its relaxation r or its stopping epsilon. `-t` is an absolute
level applied to |x|: every sample of either polarity at or over it is treated as clipped and reconstructed, every one
under it is kept (a tone clipped at +0.3 only, its bottom clean to -0.6, declipped at `-t` 0.2999997 had 16,040 of its
clean bottom samples rewritten, by up to 0.30). A probe on synthetic tones clipped at 0.3, 0.5, 0.7 and 0.95
(docs/configuration.md, "Declip Threshold") read:

- `-t` at the plateau's own level: +23.3 to +23.7 dB SDR, no sample under it changed, every clipped sample kept at or
  over it;
- `-t` 0.05 % to 1 % under it: the same gain, but the reliable samples between `-t` and the plateau are rewritten too
  (up to 0.008-0.044 of full scale);
- `-t` over every sample (1.5 included): nothing changed at all.

So `-t` must sit on the plateau and never under any unclipped sample. `detected` measures, on the declip's own input
and only when the declip runs (the command carries `DETECTED`, so the stage cache keys on the mode, and the runner
resolves it), each channel's plateaus per polarity: runs of `CLIP_MIN_RUN` or more samples within `CLIP_FLAT` of the
polarity's peak whose neighbours differ by at most `FLAT_TOL` of it (a clip writes one value; a smooth crest moves
every sample) and that end in a step of `EDGE_REL` of the peak or `EDGE_ABS`, whichever is larger (a quantised crest
steps one LSB). A channel's `-t` is `MARGIN` under its highest plateau; a polarity with no plateau whose peak reaches
it moves `-t` to `cathar_declip_threshold` when that clears the peak, or else just over the channel's peak, where
the declip changes nothing. A channel with no plateau keeps `cathar_declip_threshold` under the same rule. The
per-channel runner (`cathar_declip_split.declip_channels`) gives each channel its own `-t`; a whole-file or event run
takes the highest, which no channel's unclipped audio reaches. `fixed` passes `cathar_declip_threshold`, as every
release has.
"""

import math

import numpy as np

from modules import config, memory_guard

# The command's placeholder in `detected` mode, resolved on the declip's input when the declip runs.
DETECTED = "detected"
# Relative step under the measured plateau: float32 and the threshold's decimal form round by up to 6e-8.
MARGIN = 1e-6
BLOCK = 1 << 20
# A channel polarity peaking under -26 dBFS is not searched: a capture that quiet holds no converter or amplifier clip.
MIN_PEAK = 0.05
CLIP_MIN_RUN = 3
CLIP_FLAT = 0.002
# A clipped run's neighbours are equal to float32 rounding; a 10 Hz crest's move 1.7e-6 of its peak per sample.
FLAT_TOL = 1e-6
# The step out of a plateau: a 16-bit crest steps one LSB (3.1e-5); a clip leaves at the waveform's slope.
EDGE_REL = 5e-4
EDGE_ABS = 2e-4
# A clip writes its plateau again and again: a level held by fewer runs is read as noise on a crest.
MIN_RUNS = 3


def _channel_peaks(path, sf):
    """Each channel's whole-file `(max, -min)`."""
    top = bottom = None
    for block in sf.blocks(str(path), blocksize=BLOCK, dtype="float32", always_2d=True):
        block = _finite(block)
        top = block.max(axis=0) if top is None else np.maximum(top, block.max(axis=0))
        bottom = -block.min(axis=0) if bottom is None else np.maximum(bottom, -block.min(axis=0))
    return [] if top is None else list(zip(top.tolist(), bottom.tolist()))


def _flat_runs(values, peak):
    """`(start, end)` sample runs of `values` (one polarity, sign-folded) of `CLIP_MIN_RUN` or more samples within
    `CLIP_FLAT` of `peak` whose neighbours differ by at most `FLAT_TOL` of it."""
    near = values >= (1.0 - CLIP_FLAT) * peak
    flat = (np.abs(np.diff(values)) <= FLAT_TOL * peak) & near[:-1] & near[1:]
    edges = np.flatnonzero(np.diff(np.concatenate(([0], flat.astype(np.int8), [0]))))
    return [(int(lo), int(hi) + 1) for lo, hi in zip(edges[::2], edges[1::2]) if hi + 1 - lo >= CLIP_MIN_RUN]


def _edge_step(values, lo, hi, level):
    """The smaller step from `level` to the samples just outside `[lo, hi)` (a clip leaves on both sides)."""
    outside = [values[index] for index in (lo - 1, hi) if 0 <= index < len(values)]
    return min((level - value for value in outside), default=0.0)


def _plateau_levels(values, peak, final):
    """`(levels, open_lo)`: the levels of the plateaus of `values` that end before its last sample (or all of them on
    the `final` block), and the start of a run still open at its end (None without one)."""
    levels, open_lo = [], None
    for lo, hi in _flat_runs(values, peak):
        if hi == len(values) and not final:
            open_lo = lo
            continue
        level = float(np.min(values[lo:hi]))
        if _edge_step(values, lo, hi, level) >= max(EDGE_REL * peak, EDGE_ABS):
            levels.append(level)
    return levels, open_lo


def _tail_start(values, peak):
    """Where the samples to carry into the next block start: the sample before the flat run (of any length) ending at
    the last sample, or the last sample when that is not near `peak` (review fix 5: a plateau split 2|1 across blocks
    was lost, one split 2|2 was read without its left edge)."""
    if values[-1] < (1.0 - CLIP_FLAT) * peak:
        return len(values) - 1
    near = values >= (1.0 - CLIP_FLAT) * peak
    flat = (np.abs(np.diff(values)) <= FLAT_TOL * peak) & near[:-1] & near[1:]
    broken = np.flatnonzero(~flat)
    return int(broken[-1]) if len(broken) else 0


class _OpenRun:
    """A plateau still open at a block's end, held as what closing it needs instead of its samples: the step into it
    (`prev`, None at the file's start), its level (its minimum), its length and its last sample."""

    def __init__(self, values, lo):
        self.prev = float(values[lo - 1]) if lo > 0 else None
        self.level = float(np.min(values[lo:]))
        self.length = len(values) - lo
        self.last = float(values[-1])

    def extent(self, values, peak):
        """How many leading `values` continue the run: within `CLIP_FLAT` of `peak`, each within `FLAT_TOL` of the last."""
        near = values >= (1.0 - CLIP_FLAT) * peak
        flat = np.abs(np.diff(np.concatenate(([self.last], values)))) <= FLAT_TOL * peak
        broken = np.flatnonzero(~(near & flat))
        return int(broken[0]) if len(broken) else len(values)

    def grow(self, values):
        """Adds `values`, all of which continue the run."""
        if len(values):
            self.level = min(self.level, float(np.min(values)))
            self.length += len(values)
            self.last = float(values[-1])

    def closed_level(self, after, peak):
        """The run's level when it is a plateau (closed by the sample `after`, None at the file's end), else None."""
        outside = [value for value in (self.prev, after) if value is not None]
        step = min((self.level - value for value in outside), default=0.0)
        return self.level if step >= max(EDGE_REL * peak, EDGE_ABS) else None


class _Polarity:
    """One channel polarity's plateau search, streamed block by block with the open run carried across blocks."""

    def __init__(self, sign, peak):
        self.sign, self.peak = sign, peak
        self.carry = np.zeros(0)
        self.run = None
        self.levels = []

    def feed(self, samples, final=False):
        """Searches `samples` after the carried open run; `final` closes a run still open at the end."""
        if self.peak < MIN_PEAK:
            return
        values = self.sign * np.asarray(samples, dtype=np.float64)
        if self.run is not None:
            values = self._extend(values, final)
            if values is None:
                return
        values = np.concatenate((self.carry, values))
        levels, open_lo = _plateau_levels(values, self.peak, final)
        self.levels += levels
        self._carry(values, open_lo)

    def _carry(self, values, open_lo):
        """Keeps the open run's state from `open_lo` for the next block, or else the samples a run continuing into it
        needs: a run too short to count yet at the block's end with the sample before it, else the last sample."""
        if open_lo is None:
            first = _tail_start(values, self.peak)
            self.carry = values[first:]
            return
        self.run, self.carry = _OpenRun(values, open_lo), np.zeros(0)

    def _extend(self, values, final):
        """Grows the open run over `values`; returns None while it stays open, else the rest of `values` after the
        run, led by the run's last sample (which no run of the rest can start from)."""
        run = self.run
        count = run.extent(values, self.peak)
        run.grow(values[:count])
        if count == len(values) and not final:
            return None
        level = run.closed_level(float(values[count]) if count < len(values) else None, self.peak)
        if level is not None:
            self.levels.append(level)
        self.run = None
        return np.concatenate(([run.last], values[count:]))


def _searchers(peaks):
    return [(_Polarity(1.0, top), _Polarity(-1.0, bottom)) for top, bottom in peaks]


def _feed(searchers, block, final):
    for channel, pair in enumerate(searchers):
        for polarity in pair:
            polarity.feed(block[:, channel], final)


def measured_plateaus(path, block=BLOCK):
    """Per channel, `((top_peak, top_levels), (bottom_peak, bottom_levels))` of the file at `path`."""
    import soundfile as sf

    searchers = _searchers(_channel_peaks(path, sf))
    for chunk in sf.blocks(str(path), blocksize=block, dtype="float32", always_2d=True):
        _feed(searchers, _finite(chunk), False)
    _feed(searchers, np.zeros((0, len(searchers))), True)
    return [tuple((polarity.peak, polarity.levels) for polarity in pair) for pair in searchers]


def threshold_for(level):
    """`-t` for a plateau at `level`: `MARGIN` under it, rounded down to 7 decimals, never over 1."""
    return min(1.0, math.floor(level * (1.0 - MARGIN) * 1e7) / 1e7)


def threshold_over(peak):
    """A `-t` over every sample peaking at `peak`, where the declip changes nothing (cathar accepts one over 1)."""
    return round(math.floor(peak * (1.0 + MARGIN) * 1e7) / 1e7 + 1e-7, 7)


def plateau_level(levels):
    """The highest level that `MIN_RUNS` or more plateaus share, or None."""
    values, counts = np.unique(np.asarray(levels, dtype=np.float64), return_counts=True)
    held = values[counts >= MIN_RUNS]
    return float(held[-1]) if len(held) else None


def _safe(wanted, unclipped, fixed, peak):
    """`wanted` when no unclipped sample reaches it, else `fixed` when that clears them, else `threshold_over(peak)`."""
    # Cathar compares inclusively after rounding the command threshold to float32.
    if np.float32(wanted) > np.float32(unclipped):
        return wanted
    return fixed if np.float32(fixed) > np.float32(unclipped) else threshold_over(peak)


def channel_threshold(polarities, fixed):
    """One channel's `-t`: just under its highest plateau, never under an unclipped polarity's peak (then `fixed`
    when that clears it, or else `threshold_over` the channel's peak)."""
    held = [(peak, plateau_level(levels)) for peak, levels in polarities]
    clipped, unclipped = _split_held(held)
    wanted = threshold_for(max(clipped)) if clipped else fixed
    return _safe(wanted, unclipped, fixed, max(peak for peak, _level in held))


def _split_held(held):
    """The plateau levels of the clipped polarities and the highest peak of the unclipped ones (0 without one)."""
    clipped = [level for _peak, level in held if level is not None]
    return clipped, max((peak for peak, level in held if level is None), default=0.0)


def channel_thresholds(path):
    """Each channel's `-t` for the file at `path` (`cathar_declip_threshold` when it cannot be read)."""
    from modules.utils import log_msg

    fixed = config.CATHAR_DECLIP_THRESHOLD
    try:
        thresholds = [channel_threshold(polarities, fixed) for polarities in measured_plateaus(path)]
    except (OSError, RuntimeError, ValueError) as exc:
        memory_guard.reraise_unrecoverable(exc)
        log_msg(f"    [Cathar] Declip threshold not measured ({exc}); keeping {fixed}", level="WARNING")
        return [fixed]
    log_msg(f"    [Cathar] Declip threshold per channel (detected): {thresholds}")
    return thresholds or [fixed]


def declip_threshold(_input_wav=None):
    """`cathar_declip_threshold`, or with `cathar_declip_threshold_mode: detected` the `DETECTED` placeholder, which
    `resolve_args` and the per-channel runner replace when the declip runs."""
    return DETECTED if config.CATHAR_DECLIP_THRESHOLD_MODE == "detected" else config.CATHAR_DECLIP_THRESHOLD


def with_threshold(cmd_args, threshold):
    """`cmd_args` with its `DETECTED` placeholder replaced by `threshold`."""
    return [str(threshold) if arg == DETECTED else arg for arg in cmd_args]


def resolve_args(cmd_args, input_wav):
    """`cmd_args` with `DETECTED` replaced by the highest channel `-t` of `input_wav` (unchanged without it)."""
    if DETECTED not in cmd_args:
        return list(cmd_args)
    return with_threshold(cmd_args, max(channel_thresholds(input_wav)))


def channel_groups(cmd_args, input_wav):
    """`[(args, channels)]`: `cmd_args` once for every channel (`channels` None) without `DETECTED` or when every
    channel of `input_wav` measures one `-t`; otherwise one entry per distinct `-t`, with the channels that take it."""
    if DETECTED not in cmd_args:
        return [(list(cmd_args), None)]
    thresholds = channel_thresholds(input_wav)
    if len(set(thresholds)) == 1:
        return [(with_threshold(cmd_args, thresholds[0]), None)]
    return [(with_threshold(cmd_args, value), _taking(thresholds, value)) for value in sorted(set(thresholds))]


def _taking(thresholds, value):
    """The channels whose `-t` is `value`."""
    return {index for index, own in enumerate(thresholds) if own == value}


def resolving(runner):
    """A `_run_cathar_step` runner that resolves `DETECTED` on its input before running `runner`; channels that measure
    different `-t` run through the per-channel declip (`cathar_declip_split.declip_channels`), each at its own."""

    def run(cmd_args, input_wav, *args, **kwargs):
        groups = channel_groups(cmd_args, input_wav)
        if len(groups) == 1:
            return runner(groups[0][0], input_wav, *args, **kwargs)
        return _per_channel(cmd_args, input_wav, *args)

    return run


def _per_channel(cmd_args, input_wav, tmp_wav, _task_desc=None, total_duration=None):
    """The declip of every channel at its own measured `-t`, merged into `tmp_wav`."""
    from modules import cathar_declip_split

    return cathar_declip_split.declip_channels(list(cmd_args), input_wav, tmp_wav, total_duration, 0.0, DETECTED)


def declip_command(threshold):
    """cathar's declip arguments at `threshold`, with `cathar_declip_method`."""
    return ["declip", "--method", config.CATHAR_DECLIP_METHOD, "--threshold", str(threshold)]


# --- The scan's clipping verdict (`declip_verdict: plateau`) ---
# A rail is absolute, so the search reads the raw scan array: a DC offset holds no flat run of its own, while any DC
# blocker moves the rail (a 2 Hz IIR tilts a plateau 2.8e-4 of its level per sample; per-block means put one rail at a
# different level in every block). Levels are clustered within `CLIP_FLAT` of the highest flat run, never of the peak,
# so an impulse over the rail does not hide it.


def _raw_flat_runs(values):
    """`(start, end)` runs of `CLIP_MIN_RUN` or more samples of `values` (one polarity, sign-folded) at or over
    `MIN_PEAK` whose neighbours differ by at most `FLAT_TOL` of their own level."""
    near = values >= MIN_PEAK
    step = np.diff(values)
    np.abs(step, out=step)
    flat = step <= FLAT_TOL * values[1:]
    del step
    flat &= near[:-1]
    flat &= near[1:]
    edge = np.zeros(1, dtype=np.int8)
    edges = np.flatnonzero(np.diff(np.concatenate((edge, flat.view(np.int8), edge))))
    return [(int(lo), int(hi) + 1) for lo, hi in zip(edges[::2], edges[1::2]) if hi + 1 - lo >= CLIP_MIN_RUN]


# A slow clip can leave its rail by less than `EDGE_REL` in the first sample; one run length further out it has fallen
# by its slope times that length, while a 16-bit crest flat for L samples has fallen about 8 LSB (2.4e-4).
EDGE_FAR = 1e-3


def _far_step(values, lo, hi, level):
    """The smaller drop from `level` one run length outside `[lo, hi)` on each side (clamped to the file)."""
    span = hi - lo
    outside = [index for index in (lo - span, hi - 1 + span) if 0 <= index < len(values)]
    return min((level - values[index] for index in outside), default=0.0)


def _steps_down(values, lo, hi, level):
    """True when `values` leaves the run `[lo, hi)` at `level` downwards on both sides, by `EDGE_REL` of it next to
    the run or by `EDGE_FAR` one run length out."""
    near = _edge_step(values, lo, hi, level) >= max(EDGE_REL * level, EDGE_ABS)
    return near or _far_step(values, lo, hi, level) >= EDGE_FAR


# A rail is the extreme a clip reached: a flat run under this share of its polarity's peak is held programme, not a
# clip (an impulse over the rail still leaves the rail well over it).
PEAK_SHARE = 0.5


def _outside(values, lo, hi):
    """The indices next to `[lo, hi)` on each side that lie in `values`, each with the index one further out."""
    return [(index, index + step) for index, step in ((lo - 1, -1), (hi, 1)) if 0 <= index < len(values)]


def _leaves_on_slope(values, lo, hi, level):
    """True when the waveform leaves the run on its own slope on one side at least: the neighbour is not held in turn,
    or it is the other rail's run and that run is left on a slope at its far end. A quantised crest steps onto another
    flat level of its own polarity on both sides, and a square wave jumps from rail to rail; a heavily overdriven sine
    may jump rail to rail in one sample too (9 kHz overdriven 4x at 48 kHz holds runs of 2-3 samples), but its runs
    on one rail or the other meet a sample between the rails."""
    outside = _outside(values, lo, hi)
    span = hi - lo
    return not outside or any(_sloped(values, index, further, level, span) for index, further in outside)


# How far a rail jump is followed across the other rail's run before it is read as a square wave's.
JUMP_SPAN = 64


def _sloped(values, index, further, level, span=0):
    """True when the neighbour at `index` is on the slope (a held step shorter than `STEP_SHARE` of the run's `span`
    is a coarse quantiser's step on the slope), or is the other rail's run left on a slope beyond it."""
    if not _held(values, index, further, level) or _short_step(values, index, further - index, level, span):
        return True
    return values[index] <= 0.0 and _jump_sloped(values, index, further - index, level)


# Review fix 7: an 8- or 12-bit clip leaves its rail down a staircase whose steps last the quantiser's step over the
# slope (8 bits, 5 Hz at 44.1 kHz: about 32 samples beside a 1,600-sample rail), while a quantised crest's next level
# is held 0.21 to 1.2 of its top run on each side (a parabola's levels widen as the square root of their depth).
STEP_SHARE = 0.1


def _short_step(values, index, step, level, span):
    """True when the held level at `index` (direction `step`) ends within `STEP_SHARE` of `span` samples."""
    limit = int(STEP_SHARE * span)
    indices = index + step * np.arange(limit + 1)
    window = values[indices[(indices >= 0) & (indices < len(values))]]
    ends = np.flatnonzero(np.abs(window - values[index]) > FLAT_TOL * level)
    return len(window) > limit and len(ends) > 0


def _jump_sloped(values, index, step, level):
    """True when the held run of the other rail from `index` (direction `step`) ends within `JUMP_SPAN` samples in a
    sample on the slope."""
    for _ in range(JUMP_SPAN):
        index += step
        if not 0 <= index < len(values):
            return False
        if abs(values[index] - values[index - step]) > FLAT_TOL * level:
            return not _held(values, index, index + step, level)
    return False


def _held(values, index, further, level):
    """True when the sample at `index` repeats at `further` within `FLAT_TOL` of `level` (a step onto a flat level)."""
    return 0 <= further < len(values) and abs(values[index] - values[further]) <= FLAT_TOL * level


# A filtered square wave rings over its own flat top (Gibbs overshoot at each edge), while a clip holds nothing above
# its rail: a crest (the samples around a run down to `CREST_SHARE` of its level, at most `CREST_SPAN` on each side)
# that reaches `EDGE_REL` of the level over it is filtering, not a clip.
CREST_SHARE = 0.5
CREST_SPAN = 4096


def _crest_edge(values, index, level, step):
    """The first index past the crest from `index` in direction `step` (bounded by `CREST_SPAN` and the file)."""
    if step < 0:
        start = max(0, index - CREST_SPAN)
        below = np.flatnonzero(values[start:index] < CREST_SHARE * level)
        return start + int(below[-1]) + 1 if len(below) else start
    stop = min(len(values), index + CREST_SPAN)
    below = np.flatnonzero(values[index:stop] < CREST_SHARE * level)
    return index + int(below[0]) if len(below) else stop


def _no_overshoot(values, lo, hi, level):
    """True when no sample of the run's crest stands over its level by `EDGE_REL` of it (or `EDGE_ABS`)."""
    start, stop = _crest_edge(values, lo, level, -1), _crest_edge(values, hi, level, 1)
    return float(np.max(values[start:stop])) <= level + max(EDGE_REL * level, EDGE_ABS)


# Review fix 5: a held DC level (a fade held at one level, a mute pedestal) is entered and left by a ramp or a step
# that never turns back up before it settles on another held level. A clipped waveform runs on past its crossing to
# the other polarity (review fix 7: the settled level must not reach under zero by more than the hold's tolerance; a
# DC-offset clip whose trough repeats for thousands of samples at 8 or 12 bits still reaches under zero), which no
# mute or DC hold does.
def _settles(values, index, step, level, rate=None):
    """True when `values` from `index` (direction `step`, at most `CREST_SPAN` samples) falls without rising by over
    the hold tolerance onto a level not under zero, held `SETTLE_S` (or `SHORT_HOLD` samples when it was reached by a
    ramp or a step rather than a smooth turn)."""
    first, stop = (max(index + 1 - CREST_SPAN, 0), index + 1) if step < 0 else (index, index + CREST_SPAN)
    side = values[first:stop][::step].astype(np.float64)
    moves = np.diff(side)
    tol = _hold_tolerance(moves, level)
    if _stair_settles(side, moves, level, tol):
        return True
    held = np.abs(moves) <= tol
    settled = np.flatnonzero(held[:-1] & held[1:])
    if not len(settled):
        return False
    first = int(settled[0])
    if np.any(moves[:first] > tol):
        return False
    arrival = np.concatenate(([side[0] - level], moves[:first]))
    return _holds_level(side[first:], tol, _hold_length(arrival, level, tol, rate))


# Review fix 7: a tape mute or a DC hold is never bit-exact; its dither or hiss must not hide it. The tolerance is the
# larger of `FLAT_TOL` of the level and `NOISE_K` times the side's noise, read robustly from its second differences
# (a ramp's are zero), capped at `NOISE_CAP` so that programme on the side never reads as held.
NOISE_K = 6.0
NOISE_CAP = 1e-3
# A 16-bit low-frequency trough repeats its sample for a handful of samples (a 20 Hz sine of 0.65 at 44.1 kHz holds
# about 5) and then turns back, while a DC hold or a mute pedestal stays put far longer: 64 samples at 44.1 kHz.
SETTLE_S = 64 / 44100
DEFAULT_RATE = 44100
# A hold reached by a ramp or a step (each of the last `ARRIVAL_MOVES` moves falling by `EDGE_REL` of the level) is a
# pedestal after `SHORT_HOLD` samples: a trough is reached by moves that shrink to the quantisation step.
SHORT_HOLD = 4
ARRIVAL_MOVES = 3


def _hold_tolerance(moves, level):
    """The hold tolerance on one side whose first differences are `moves`."""
    curve = np.abs(np.diff(moves))
    noise = float(np.median(curve)) / (0.6745 * math.sqrt(6.0)) if len(curve) else 0.0
    return max(FLAT_TOL * level, min(NOISE_K * noise, NOISE_CAP))


def _hold_length(arrival, level, tol, rate):
    """`SHORT_HOLD` when the `arrival` moves (led by the step out of the run) are a ramp's or a step's landing
    (`_ramp_landing`), else `SETTLE_S` at `rate` in samples."""
    if _ramp_landing(arrival, level, tol):
        return SHORT_HOLD
    return int(round(SETTLE_S * (rate or DEFAULT_RATE)))


# Review fix 8: a hard clip's edge runs down the waveform's slope onto the other rail, which stops it part way through
# a sample step (the last move under `CUT_SHARE` of the one before), while a ramp or a staircase lands on its level in
# a whole step.
CUT_SHARE = 0.9
# Review fix 9: a ramp's fade can land on its level part way through its final step too (68 of 68 such pedestals read
# as clips under fix 8), so a cut-short landing is a ramp's when the `STEADY_MIN` or more moves between the step out
# of the run and the landing are steady: equal within the hold tolerance, or within one quantiser step (a quantised
# ramp alternates between two steps one quantum apart). A sine's edge curves from rail to rail (its moves grow and
# shrink, by 4.6 % even across the zero of a 1.5 sine clipped at 0.9 and 0 on a 0.45 offset), which a ramp's never do;
# at 8 bits that curve hides inside one quantum over 8 moves (1 kHz at 96 kHz), so the run must be 16 moves long. A
# whole-step landing keeps fix 8's short hold only on a quiet side: hiss that drives the tolerance to `NOISE_CAP` lets
# a clipped trough pass for a 4-sample hold on some noise draws. Over the review's sweep (clips 50 Hz-8 kHz, 8-24 bits,
# 44.1-96 kHz, three offsets and three rails, hiss to -40 dBFS over 6 seeds; five pedestal shapes) this fixed 313
# verdicts and changed none fix 8 had right. A sample-rate-locked clip whose trough sample lands exactly on its rail
# still reads as a pedestal: a quarter-cosine fade lands the same way in a whole, steepest step.
STEADY_MIN = 16


def _ramp_landing(arrival, level, tol):
    """True when the last `ARRIVAL_MOVES` of `arrival` fall steeply and land as a ramp's or a step's do
    (`_steady_body`)."""
    last = arrival[-ARRIVAL_MOVES:]
    steep = bool(np.all(last < -max(EDGE_REL * level, 2.0 * tol)))
    return steep and _steady_body(arrival, _cut_short(last), tol)


def _steady_body(arrival, cut, tol):
    """True for a whole-step landing on a quiet side, or a landing a rail did not `cut` short after `STEADY_MIN` or
    more steady moves (those after the step out of the run)."""
    if not cut:
        return tol < NOISE_CAP
    return len(arrival) - 2 >= STEADY_MIN and _steady(arrival[1:-1], tol)


def _cut_short(last):
    """True when the final arrival move in `last` is under `CUT_SHARE` of the move before it (a rail cut it)."""
    return len(last) > 1 and bool(last[-1] > CUT_SHARE * last[-2])


def _steady(moves, tol):
    """True when `moves` spread by at most their smallest change over `tol` (one quantum, 0 without one) plus twice
    `tol`: a quantised ramp alternates between two steps one quantum apart, while a curve's changes add up."""
    changes = np.abs(np.diff(moves))
    steps = changes[changes > tol]
    quantum = float(np.min(steps)) if len(steps) else 0.0
    return float(np.ptp(moves)) <= quantum + 2.0 * tol


def _holds_level(side, tol, length, floor=0.0):
    """True when the first `length` samples of `side` sit within `tol` of their median, which is not under `floor`, and
    `side` leaves that level upwards or not at all (a quantised slope's step leaves it downwards)."""
    stretch = side[:length]
    if len(stretch) < length:
        return False
    centre = float(np.median(stretch))
    held = centre >= floor - tol and bool(np.all(np.abs(stretch - centre) <= tol))
    return held and _leaves_up(side, centre, tol)


def _leaves_up(side, centre, tol):
    """True when the first sample of `side` off `centre` by over `tol` lies over it (or none does)."""
    off = np.flatnonzero(np.abs(side - centre) > tol)
    return not len(off) or bool(side[off[0]] > centre)


# Review fix 10 (B): an 8-bit staircase fade (steps of one quantum, each held the same few samples) never settled for
# fix 7's hold, so its pedestals read as clips (219 of 480 in the review's sweep). A side that leaves the run down
# `STAIR_STEPS` or more equal steps (within `STAIR_SPREAD`) held exactly the same `hold` of two samples or more is a staircase; it settles
# where the pattern ends, on a level held longer than one of its steps, under zero too (a staircase between -0.3 and
# 0.5 is a fade; a clipped trough never descends in equal holds). A clipped sine's quantised edge never keeps
# its holds equal from the rail onwards (its slope changes), and where it does stop on the other rail the level
# still has to pass `_holds_level`.
STAIR_STEPS = 3
# Steps quantised again at a finer depth (1/127 at 16 bits) differ by an LSB, so they are equal within this share.
STAIR_SPREAD = 0.25


def _stair_settles(side, moves, level, tol):
    """True when `side` (first differences `moves`) descends a staircase onto a level held longer than its steps."""
    stair = _stair_landing(side[0] - level, moves, tol)
    if stair is None:
        return False
    landing, hold = stair
    return _holds_level(side[landing:], tol, max(SHORT_HOLD, hold + 1), -math.inf)


def _stair_landing(first, moves, tol):
    """`(index, hold)` of the landing of a staircase side (its step out of the run `first`, any step down, then
    `moves`), or None."""
    steps = np.flatnonzero(np.abs(moves) > tol)
    gaps = np.diff(steps)
    if len(gaps) < STAIR_STEPS or gaps[0] < 2:
        return None
    count = _regular_count(gaps)
    if count < STAIR_STEPS or not _equal_steps(first, moves[steps[: count + 1]], tol):
        return None
    return int(steps[count]) + 1, int(gaps[0])


def _regular_count(gaps):
    """How many of `gaps` from the first are equal to it."""
    unequal = np.flatnonzero(gaps != gaps[0])
    return int(unequal[0]) if len(unequal) else len(gaps)


def _equal_steps(first, used, tol):
    """True when the step out `first` and the staircase's steps `used` all fall, `used` within `STAIR_SPREAD`."""
    top = float(np.max(used))
    return max(first, top) < -tol and float(np.ptp(used)) <= max(tol, -STAIR_SPREAD * top)


# Review fix 10 (A): a sample-rate-locked clip (1 or 3 kHz at 48 kHz) lands a sample exactly on its other rail in a
# whole, steepest step, as a quarter-cosine fade lands on its base, so both pass for a pedestal on the arrival alone.
# They differ where they leave the run: a fade leaves its level with no slope (its curve peaks at the run's edge),
# while a clip's waveform arrives at the rail still rising and would have gone on over it. A parabola fitted to the
# side's samples down to half the level peaks back over the run, `OVERSHOOT_SHARE` of the fit's fall or more over the
# level, only for a clip. Counted from the side's first sample (0, the run spanning -1 to -span), the vertex is taken
# from -1.5 to -2 * span: a fade's fit peaks at the edge (above -1.5), and a slow clip's fit can peak past the run's
# far end (on the review's sweep, holding the window to -span - 0.5 turned 282 clips, 50 Hz at 8 bits among them,
# into pedestals and fixed none). A ramp or a staircase fits a line, whose vertex lies far outside the window.
OVERSHOOT_SHARE = 0.1


def _overshoots(values, index, step, level, span):
    """True when the side from `index` (direction `step`) extrapolates back over the run of `span` samples at `level`
    to a crest `OVERSHOOT_SHARE` of its fall over the level."""
    side = values[index::step][:CREST_SPAN]
    below = np.flatnonzero(side <= 0.5 * level)
    count = min(max(int(below[0]) + 1 if len(below) else len(side), 3), len(side))
    if count < 3:
        return False
    curve, slope, base = np.polyfit(np.arange(count, dtype=np.float64), side[:count].astype(np.float64), 2)
    if curve >= 0.0:
        return False
    vertex = -slope / (2.0 * curve)
    crest = base - slope * slope / (4.0 * curve)
    fall = level - float(side[count - 1])
    return -2.0 * span <= vertex <= -1.5 and crest - level >= OVERSHOOT_SHARE * fall


def _pedestal(values, lo, hi, level, rate=None):
    """True when the run settles on a held level on both sides (a DC hold, not a rail) and its edges do not run on
    over it (`_overshoots`)."""
    if lo == 0 or hi >= len(values):
        return False
    held = _settles(values, lo - 1, -1, level, rate) and _settles(values, hi, 1, level, rate)
    return held and not _edges_overshoot(values, lo, hi, level)


def _edges_overshoot(values, lo, hi, level):
    """True when either side of the run `[lo, hi)` `_overshoots` it."""
    return any(_overshoots(values, index, step, level, hi - lo) for index, step in ((lo - 1, -1), (hi, 1)))


def _clip_shaped(values, lo, hi, level, rate=None):
    """The verdict's rule for a run: left on its own slope (or a rail jump that ends on one) with no overshoot, and
    not a held DC level."""
    shaped = _leaves_on_slope(values, lo, hi, level) and _no_overshoot(values, lo, hi, level)
    return shaped and not _pedestal(values, lo, hi, level, rate)


def _is_plateau(values, run, peak, rate=None):
    """True for a run `(lo, hi, level)` at or near its polarity's extreme that leaves downwards on its own slope."""
    lo, hi, level = run
    return level >= PEAK_SHARE * peak and _steps_down(values, lo, hi, level) and _clip_shaped(values, lo, hi, level, rate)


def _run_fragments(values):
    """Bound the temporary arrays used to find flat runs, keeping absolute indices for both distant probes."""
    for start in range(0, len(values), BLOCK):
        # A run at the cut reappears in full or in part, even if it ends exactly there.
        first = max(0, start - CLIP_MIN_RUN)
        stop = min(start + BLOCK, len(values))
        for lo, hi in _raw_flat_runs(values[first:stop]):
            yield first + lo, first + hi, first + hi == stop and stop < len(values)


def _joined_runs(values):
    """Close each run once, at its actual end, even if it spans several search blocks."""
    start = None
    for lo, hi, continues in _run_fragments(values):
        if start is None:
            start = lo
        if not continues:
            yield start, hi
            start = None


def _down_runs(values):
    """`(lo, hi, level)` of every flat run of one sign-folded polarity `values` that steps down on both sides."""
    runs = ((lo, hi, float(np.min(values[lo:hi]))) for lo, hi in _joined_runs(values))
    return [run for run in runs if _steps_down(values, *run)]


def _plateaus(values, runs, rate=None):
    """The levels of the `runs` that are clip plateaus: near the polarity's peak, left on the waveform's slope."""
    peak = float(np.max(values)) if len(values) else 0.0
    return [run[2] for run in runs if _is_plateau(values, run, peak, rate)]


def _finite(values):
    """`values` with each NaN or infinite sample set to 0, which breaks any run it falls in and adds no peak (finite
    `values` are returned as they are)."""
    finite = np.isfinite(values)
    return values if finite.all() else np.where(finite, values, 0.0)


def polarity_levels(values, rate=None):
    """The levels of the plateaus of one sign-folded polarity `values` (non-finite samples break runs, `_finite`)."""
    values = _finite(values)
    return _plateaus(values, _down_runs(values), rate)


def polarity_summary(values, rate=None):
    """`(peak, run_levels, candidate_levels)` of one sign-folded polarity `values`: its peak, the levels of its flat
    runs stepping down on both sides, and of those that leave on the waveform's slope (the peak share is applied when
    summaries are combined, `summaries_clipped`); non-finite samples break runs (`_finite`)."""
    values = _finite(values)
    runs = _down_runs(values)
    peak = float(np.max(values)) if len(values) else 0.0
    candidates = [level for lo, hi, level in runs if _clip_shaped(values, lo, hi, level, rate)]
    return peak, [level for _lo, _hi, level in runs], candidates


def summaries_clipped(summaries):
    """`polarity_clipped` over the blocks whose `polarity_summary` are `summaries`."""
    summaries = list(summaries)
    levels = [level for _peak, runs, _cands in summaries for level in runs]
    return bool(levels) and _top_held(summaries, max(levels))


def _candidates(summaries):
    return [level for _peak, _runs, cands in summaries for level in cands]


def _top_held(summaries, top):
    """True when `MIN_RUNS` candidates near the summaries' peak sit within `CLIP_FLAT` of the top flat run `top`."""
    floor = PEAK_SHARE * max(summary[0] for summary in summaries)
    plateaus = [level for level in _candidates(summaries) if level >= floor]
    return sum(level >= (1.0 - CLIP_FLAT) * top for level in plateaus) >= MIN_RUNS


def polarity_clipped(values, rate=None):
    """True when `MIN_RUNS` or more plateaus of one sign-folded polarity sit within `CLIP_FLAT` of its highest flat
    run (any flat run stepping down on both sides, plateau or not, so a lone run over the rail still vetoes it)."""
    return summaries_clipped([polarity_summary(values, rate)])


def top_cluster_held(levels):
    """True when `MIN_RUNS` or more plateaus sit within `CLIP_FLAT` of the highest one (no flat run above them)."""
    if not levels:
        return False
    top = max(levels)
    return sum(level >= (1.0 - CLIP_FLAT) * top for level in levels) >= MIN_RUNS


def _columns(values):
    """The channels of the raw in-memory `values` (a 1-D signal is one channel; empty holds none)."""
    values = np.array(values, dtype=np.float64, ndmin=2)
    values = values.T if values.shape[0] == 1 and values.shape[1] > 1 else values
    return list(values.T) if len(values) else []


def array_plateaus(values, rate=None):
    """Per channel, `(top_levels, bottom_levels)`: the plateau levels of the raw in-memory `values`."""
    return [(polarity_levels(column, rate), polarity_levels(-column, rate)) for column in _columns(values)]


def plateau_clipped(signal, rate=None):
    """True when any channel polarity of the raw `signal` holds `MIN_RUNS` plateaus at its highest flat level."""
    return any(polarity_clipped(sign * column, rate) for column in _columns(signal) for sign in (1.0, -1.0))


def declips_with_spade():
    """Whether `cathar_declip_method` is SPADE, the one whose confined run is proven identical."""
    return config.CATHAR_DECLIP_METHOD == "spade"
