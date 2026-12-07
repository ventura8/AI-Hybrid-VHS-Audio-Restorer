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

from modules import config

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
        """Keeps the last sample, or the open run's state from `open_lo`, for the next block."""
        if open_lo is None:
            self.carry = values[-1:]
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
        _feed(searchers, chunk, False)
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
    if wanted > unclipped:
        return wanted
    return fixed if fixed > unclipped else threshold_over(peak)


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


def resolving(runner):
    """A `_run_cathar_step` runner that resolves `DETECTED` on its input before running `runner`."""

    def run(cmd_args, input_wav, *args, **kwargs):
        return runner(resolve_args(cmd_args, input_wav), input_wav, *args, **kwargs)

    return run


def declip_command(threshold):
    """cathar's declip arguments at `threshold`, with `cathar_declip_method`."""
    return ["declip", "--method", config.CATHAR_DECLIP_METHOD, "--threshold", str(threshold)]


# --- The scan's clipping verdict (`declip_verdict: plateau`) ---
# The DC blocker before the verdict: each 0.5 s block (one period at 2 Hz) loses its own mean. A 2 Hz IIR highpass
# tilts a held plateau by about 2.8e-4 of its level per sample, 280 times `FLAT_TOL`, so it would hide every clip.
DC_BLOCK_HZ = 2.0


def dc_blocked(signal, rate):
    """`signal` (samples x channels) with each `1 / DC_BLOCK_HZ` s block's mean removed per channel, in float64."""
    values = np.array(signal, dtype=np.float64, ndmin=2)
    values = values.T if values.shape[0] == 1 else values
    step = max(int(rate / DC_BLOCK_HZ), 1)
    for block in np.array_split(values, range(step, len(values), step)):
        block -= block.mean(axis=0)
    return values


def array_plateaus(values):
    """Per channel, `((top_peak, top_levels), (bottom_peak, bottom_levels))` of an in-memory `values` array."""
    peaks = list(zip(values.max(axis=0).tolist(), (-values.min(axis=0)).tolist())) if len(values) else []
    searchers = _searchers(peaks)
    _feed(searchers, values, True)
    return [tuple((polarity.peak, polarity.levels) for polarity in pair) for pair in searchers]


def plateau_clipped(signal, rate):
    """True when any channel polarity of the DC-blocked `signal` holds a clip plateau at its own peak level."""
    return any(plateau_level(levels) is not None for pair in array_plateaus(dc_blocked(signal, rate)) for _peak, levels in pair)
