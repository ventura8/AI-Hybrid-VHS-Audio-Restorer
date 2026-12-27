"""The planned hiss versions: the finished safe version turned down where the source shows hiss alone.

Pass 2 compares whole-tape versions region by region (`two_pass_region_candidates`). These three are not another run of
the engine: each is the safe version (`Incumbent.path`) times a bounded gain (`modules/planned_hiss_gain.py`), so the
programme the engine restored stays as it is and only the hiss left beside it falls. They differ in strength:

- `planned_hiss_light`: at most 12 dB, the pauses at most 1.5 dB further than the hiss under the programme;
- `planned_hiss`: at most 24 dB and 3.5 dB further;
- `planned_hiss_deep`: at most 24 dB, the pauses as far as the threshold in quiet.

The gate still chooses: a region whose guards refuse all three keeps the safe version. All of a run's versions are
written in one pass over the tape, in blocks, so a long tape holds about as much memory as a short one. A cell at gain 1
adds nothing, so a tape without a hiss-only cell comes out sample for sample as the safe version. A dropout the source
shows as damage is filled first (`modules/planned_repair.py`), on a copy the safe version never sees. CPU only.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from . import planned_hiss_gain as gains
from . import planned_repair, region_blend, two_pass_sha
from .hygiene import atomic_target, remove_stale
from .two_pass_presets import DERIVED_CANDIDATES
from .two_pass_stamps import fingerprint, fresh_dir
from .two_pass_timing import timed
from .utils import log_msg
from .wav_rf64 import sf_format

STRENGTHS = dict(zip(DERIVED_CANDIDATES, (gains.Strength(12.0, 1.5), gains.Strength(24.0, 3.5), gains.Strength(24.0, None))))
FOLDER, REVISION = "planned_hiss", "planned-hiss-v3"
FRAME, HOP = region_blend.FRAME, region_blend.HOP
# A block's frames and the frames read around it: every reading of the block's own frames is then the whole tape's.
CORE_FRAMES, AROUND_FRAMES = 8 * gains.RESIDUAL_STEP, 2 * gains.RESIDUAL_STEP
SMOOTH_REACH = 4
# The most smoothed source frames one scene's ceiling is read from (about 260 MB); a longer scene is thinned evenly.
MAX_SCENE_ROWS = 65536
MONO_BLOCK = 1 << 20
RESAMPLE_RATIO_CAP = 1024
_SCENES = ContextVar("planned_hiss_scenes", default=None)


def is_planned_hiss(name):
    """Whether region candidate `name` is one of these versions."""
    return name in STRENGTHS


@contextmanager
def on_scenes(segmentation):
    """Pass 1's scenes, for the versions rendered inside the block."""
    token = _SCENES.set((segmentation.rate, tuple((scene.start, scene.stop) for scene in segmentation.scenes)))
    try:
        yield
    finally:
        _SCENES.reset(token)


def version(name, original, folder, incumbent, names=DERIVED_CANDIDATES):
    """The WAV of version `name`; the first call of a run writes every version of `names`."""
    if name not in incumbent.planned:
        wanted = tuple(dict.fromkeys((*filter(is_planned_hiss, names), name)))
        incumbent.planned.update(render(original, incumbent.path, Path(folder) / FOLDER, wanted))
    return incumbent.planned[name]


@timed("planned hiss versions")
def render(original, safe, folder, names):
    """`{name: wav}` of `names`, written into `folder` (kept from an earlier run on the same audio, scenes and level)."""
    from .ear import hiss_floor

    held = _SCENES.get()
    damage = planned_repair.damaged_dropouts(original, folder.parent)
    source_shas = (two_pass_sha.file_sha256(original), two_pass_sha.file_sha256(safe))
    fresh_dir(folder, fingerprint(REVISION, *source_shas, held, hiss_floor.L_CRIT_DB, planned_repair.stamp(damage)))
    found = {name: folder / f"{name}.wav" for name in names}
    missing = {name: path for name, path in found.items() if not path.is_file()}
    if missing:
        _write(original, safe, (held, damage), missing)
    return found


def _write(original, safe, facts, targets):
    """Every version of `{name: path}` in one pass over the tape; `facts` is `(pass 1's scenes, damaged dropouts)`."""
    from .ear import judge

    held, damage = facts

    def write(scratch):
        source, output, rate, out_state = _signals(original, safe, scratch.allocate)
        tape = _tape((source, output, rate), _spans(held, rate, len(output)))
        log_msg(f"    [Two-pass] Planned hiss versions: {', '.join(targets)} from the safe version over {len(tape.scenes)} scene(s).")
        lags = planned_repair.channel_lags(original, safe) if damage else None
        base = planned_repair.base(safe, damage, lags, next(iter(targets.values())).parent)
        _write_from_base(base, safe, (source, output, out_state), tape, targets)

    judge.with_scratch(safe, write)


def _write_from_base(base, safe, state, tape, targets):
    """Write every version from `base`, refreshing the gain's output signal when repaired, then drop `repaired.wav`."""
    source, output, out_state = state
    try:
        if base != safe:
            _read_mono_into(base, output, out_state)
        with sf.SoundFile(str(base)) as handle:
            _write_versions(handle, (source, output), tape, targets)
    finally:
        if base != safe:
            remove_stale(base)


def _signals(original, safe, allocate):
    """`(source, safe version, rate, safe channel state)`: mono, DC-free source at the safe version's rate and timeline."""
    from .ear import pair_alignment

    source, source_rate, _src_state = _mono_signal(original, allocate)
    _remove_dc(source)
    output, rate, out_state = _mono_signal(safe, allocate)
    source = _to_rate(source, source_rate, rate, allocate)
    alignment = pair_alignment.read_alignment(source[: len(output) + rate], output, rate)
    return _shifted(source, alignment.applied_lag, len(output), allocate), output, rate, out_state


def _mono_signal(path, allocate):
    """`(mono, rate, state)`: `path` mixed the way `source_profile` mixes it, block by block into `allocate`."""
    from .ear import source_profile

    state = source_profile.channel_state_file(path)
    with sf.SoundFile(str(path)) as handle:
        mono = allocate(handle.frames, np.float32)
        count = _fill_mono(handle, mono, state)
        return mono[:count], int(handle.samplerate), state


def _read_mono_into(path, target, state):
    """Overwrite `target` with `path` mixed under `state`, block by block."""
    with sf.SoundFile(str(path)) as handle:
        _fill_mono(handle, target, state)


def _fill_mono(handle, target, state):
    from .ear import source_profile

    start = 0
    for block in handle.blocks(blocksize=MONO_BLOCK, dtype="float32", always_2d=True):
        stop = start + len(block)
        target[start:stop] = source_profile.profile_mono(block, state)
        start = stop
    return start


def _mean(mono):
    """The mean of `mono` in float64, read block by block."""
    if not len(mono):
        return 0.0
    total = sum(float(np.sum(mono[slice(i, i + MONO_BLOCK)], dtype=np.float64)) for i in range(0, len(mono), MONO_BLOCK))
    return total / len(mono)


def _remove_dc(mono):
    """Subtract `mono`'s mean in place, block by block."""
    mean = np.float32(_mean(mono))
    if mean:
        for start in range(0, len(mono), MONO_BLOCK):
            mono[slice(start, start + MONO_BLOCK)] -= mean
    return mono


def _to_rate(audio, rate_in, rate_out, allocate):
    """`audio` resampled from `rate_in` to `rate_out` into `allocate`, in bounded blocks when long."""
    if rate_in == rate_out or not len(audio):
        return audio
    common = gcd(rate_in, rate_out)
    up, down = rate_out // common, rate_in // common
    if len(audio) <= MONO_BLOCK or max(up, down) > RESAMPLE_RATIO_CAP:
        return _resample_whole(audio, up, down, allocate)
    return _resample_blocked(audio, up, down, allocate)


def _resample_whole(audio, up, down, allocate):
    resampled = resample_poly(audio, up, down)
    cast = allocate(len(resampled), np.float32)
    cast[...] = resampled
    return cast


def _resample_blocked(audio, up, down, allocate):
    """Overlap-discard `resample_poly` in ~1M-sample blocks so a 4 h tape holds flat RAM."""
    target_len = (len(audio) * up + down - 1) // down
    cast = allocate(target_len, np.float32)
    step_units = max(1, MONO_BLOCK // down)
    step_in, step_out = step_units * down, step_units * up
    pad_in = max(2, (32 + up - 1) // up) * down
    for start_in in range(0, len(audio), step_in):
        _resample_block(audio, cast, (start_in, step_in, step_out, pad_in), (up, down))
    return cast


def _resample_block(audio, cast, grid, ratio):
    start_in, step_in, step_out, pad_in = grid
    up, down = ratio
    stop_in = min(len(audio), start_in + step_in)
    lo_in, hi_in = max(0, start_in - pad_in), min(len(audio), stop_in + pad_in)
    piece = resample_poly(audio[lo_in:hi_in], up, down)
    trim = ((start_in - lo_in) // down) * up
    start_out = (start_in // down) * up
    want = len(cast) - start_out if stop_in == len(audio) else step_out
    cast[slice(start_out, start_out + want)] = piece[slice(trim, trim + want)]


def _shifted(source, lag, count, allocate):
    """`source` delayed by `lag` samples (advanced when negative) and cut or padded to `count`."""
    moved = allocate(count, np.float32)
    moved[:] = 0
    first = max(0, lag)
    stop = max(first, min(count, len(source) + lag))
    moved[slice(first, stop)] = source[slice(first - lag, stop - lag)]
    return moved


def _span(scene, own, rate):
    return int(np.ceil(scene[0] * rate / (own * HOP))), int(np.ceil(scene[1] * rate / (own * HOP)))


def _spans(held, rate, count):
    """Each scene's `[first, stop)` frames at `rate`; the last scene runs to the tape's end."""
    end = frame_count(count)
    if not held or not held[1]:
        return [(0, end)]
    own, scenes = held
    spans = [_span(scene, own, rate) for scene in scenes]
    return [*spans[:-1], (spans[-1][0], max(spans[-1][1], end))]


def frame_count(samples):
    """How many frames, centred a hop apart from sample 0, reach `samples` samples."""
    return samples // HOP + 2


def _tape(signals, spans):
    """The `planned_hiss_gain.Tape` of `(source, output, rate)`: its pauses, its anchor and each scene's levels."""
    from .ear import hiss_floor

    source, output, rate = signals
    count = frame_count(len(output))
    clipped = _clipped_spans(spans, count)
    freqs = np.fft.rfftfreq(FRAME, 1 / rate)
    pause, anchors = _scene_pauses((source, rate), _frame_mask(_pause_mask(source, rate), rate, count), clipped, freqs)
    facts = (freqs, gains.white_bias(rate), hiss_floor.L_CRIT_DB - hiss_floor.loud_db(output))
    scenes = _scenes((source, output), pause, clipped, facts, anchors)
    return gains.Tape(freqs, pause, scenes, _anchor_db(signals, freqs), facts[1])


def _clipped_spans(spans, count):
    """Non-empty scene spans clipped to `[0, count)`."""
    return [(first, min(stop, count)) for first, stop in spans if first < min(stop, count)]


def _scene_pauses(signal, pause, spans, freqs):
    """Fill `pause` (and its scene anchor) from a scene's own source only where the tape's mask left too few pauses."""
    need = gains.min_level_frames(signal[1])
    anchors = {}
    for span in spans:
        if int(pause[slice(*span)].sum()) < need:
            anchor = _fill_scene_pause(signal, pause, span, (need, freqs))
            if anchor is not None:
                anchors[span] = anchor
    return pause, anchors


def _fill_scene_pause(signal, pause, span, context):
    """Replace `pause[first:stop]` from that scene's own source slice; return its anchor when it now has enough pauses."""
    source, rate = signal
    lo, hi = min(len(source), span[0] * HOP), min(len(source), span[1] * HOP)
    if lo == 0 and hi == len(source):
        return None
    piece = source[lo:hi]
    local = _frame_mask(_pause_mask(piece, rate), rate, span[1] - span[0])
    pause[slice(*span)] = local
    return _anchor_db((piece, None, rate), context[1]) if int(local.sum()) >= context[0] else None


def _pause_mask(source, rate):
    """The ear's 20 ms pause mask on `source` with its DC offset removed, read in 60 s chunks."""
    from .ear import hiss_floor, pause_metrics

    frame = max(1, int(pause_metrics.FRAME_S * rate))
    if len(source) < 4 * hiss_floor.FRAME:
        return np.zeros(len(source) // frame, dtype=bool)
    mean = _mean(source)
    step = int(round(hiss_floor.MASK_CHUNK_S / pause_metrics.FRAME_S)) * frame
    chunks = (np.asarray(source[a:b], dtype=np.float64) - mean for a, b in hiss_floor.chunk_bounds(len(source), step))
    return np.concatenate([pause_metrics.true_pause_mask(chunk, rate)[0] for chunk in chunks])


def _frame_mask(mask, rate, count):
    """The ear's 20 ms pause mask on the STFT's frames; none on a tape too short to have one."""
    from .ear import pause_metrics

    if not len(mask):
        return np.zeros(count, dtype=bool)
    step = max(1, int(pause_metrics.FRAME_S * rate))
    return mask[np.minimum(np.arange(count) * HOP // step, len(mask) - 1)]


def _anchor_db(signals, freqs):
    """The source's own hiss level per bin (dB), as the ear anchors its hiss readings; None when it was not read."""
    from .ear import judge

    anchor = judge._source_side(signals[0], signals[2])[1]
    anchor = anchor.for_programme() if anchor is not None else None
    if anchor is None or anchor.level is None:
        return None
    level = np.asarray(anchor.level, dtype=float)
    read = np.isfinite(level) & (level > 0)
    if read.sum() < 2:
        return None
    return np.interp(freqs, np.asarray(anchor.centres)[read], 10 * np.log10(level[read]))


class _SceneRows:
    """One scene's frames, gathered block by block: the smoothed source its ceiling is read from and the safe
    version's band levels in its pauses."""

    def __init__(self, span, pause):
        self.first, self.stop = span
        self.paused = self.first + np.flatnonzero(pause[slice(*span)])
        self.has_pauses = len(self.paused) > gains.MIN_PAUSE_FRAMES
        wanted = self.paused if self.has_pauses else np.arange(self.first, self.stop)
        self.wanted = wanted[:: max(1, int(np.ceil(len(wanted) / MAX_SCENE_ROWS)))]
        self.rows, self.levels = [], []

    def add(self, first, coarse, levels):
        """The block starting at frame `first`: its smoothed source and the safe version's band levels."""
        self.rows.append(coarse[_inside(self.wanted, first, len(coarse))])
        self.levels.append(levels[_inside(self.paused, first, len(levels))])

    def scene(self, facts, anchor_db=None):
        """The `Scene`; `facts` is `(bin frequencies, white bias, dB from full scale to the listener's level)`."""
        freqs, bias, spl_db = facts
        ceiling = gains.ceiling(np.concatenate(self.rows), self.has_pauses, bias)
        excess = gains.excess(np.concatenate(self.levels), freqs, spl_db)
        self.rows, self.levels = [], []
        return gains.Scene(self.first, self.stop, ceiling, excess, anchor_db)


def _inside(frames, first, count):
    """The entries of `frames` in a block of `count` from `first`, on the block's own index."""
    low, high = np.searchsorted(frames, (first, first + count))
    return frames[low:high] - first


def _scenes(signals, pause, spans, facts, anchors):
    """Every scene's levels, read in one pass over the tape; a scene's rows are dropped once it is read."""
    waiting, found = [_SceneRows(span, pause) for span in _clipped_spans(spans, len(pause))], []
    index, centres = gains.bands(facts[0])
    member = (index[:, None] == np.arange(len(centres))[None]).astype(np.float32)
    for first, stop in _blocks(len(pause)):
        _add_block(waiting, (first, stop), _smoothed(signals, (first, stop, len(pause)), member))
        done, waiting = _parted(waiting, stop)
        found += [scene.scene(facts, anchors.get((scene.first, scene.stop))) for scene in done]
    return tuple(found)


def _add_block(waiting, block, read):
    """The block's rows to every scene that has begun."""
    first, stop = block
    for scene in waiting:
        if scene.first < stop:
            scene.add(first, *read)


def _parted(waiting, stop):
    """`(scenes that end by frame stop, the others)`."""
    return [scene for scene in waiting if scene.stop <= stop], [scene for scene in waiting if scene.stop > stop]


def _smoothed(signals, block, member):
    """A block's smoothed source power and the safe version's power per band."""
    first, stop, count = block
    low, high = max(0, first - SMOOTH_REACH), min(count, stop + SMOOTH_REACH)
    coarse = gains.box(_mono_power(signals[0], low, high), 9, 9)[slice(first - low, stop - low)]
    return coarse, _mono_power(signals[1], first, stop) @ member


def _blocks(count):
    """The tape's frames in blocks of `CORE_FRAMES`."""
    return [(first, min(count, first + CORE_FRAMES)) for first in range(0, count, CORE_FRAMES)]


def _reach(first, stop):
    """`(first sample, samples)` frames `[first, stop)` read: each is centred on its hop."""
    return first * HOP - FRAME // 2, (stop - first - 1) * HOP + FRAME


def _mono_power(signal, first, stop):
    return gains.power_of(gains.spectra(region_blend.ArraySource(signal).read(*_reach(first, stop))[:, 0]))


def _write_versions(handle, signals, tape, targets):
    """Each version's file, block by block."""
    layout = (handle.samplerate, handle.channels, "FLOAT")
    with ExitStack() as stack:
        adders = {}
        for name, path in targets.items():
            partial = stack.enter_context(atomic_target(path))
            writer = sf.SoundFile(str(partial), "w", *layout, format=sf_format(handle.frames, handle.channels))
            adders[name] = _Adder(stack.enter_context(writer), handle)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=max(1, len(adders)), thread_name_prefix="planned-hiss"))
        for first, stop in _blocks(len(tape.pause)):
            _write_block(handle, signals, tape, (first, stop), (adders, pool))


def _write_block(handle, signals, tape, block, writers):
    """One block of every version: the gain read with the tape around it, applied to the safe version's own channels.
    Each version has its own writer, so the versions of a block are made side by side."""
    first, stop = block
    adders, pool = writers
    low, high = max(0, first - AROUND_FRAMES), min(len(tape.pause), stop + AROUND_FRAMES)
    cells = gains.cells(tape, low, *(_mono_power(signal, low, high) for signal in signals))
    own = region_blend.read_at(handle, *_reach(first, stop))
    spectra = [gains.spectra(channel) for channel in own.T]

    def add(name):
        gain = gains.gain_db(tape, cells, STRENGTHS[name])[slice(first - low, stop - low)]
        adders[name].add(own, spectra, 10 ** (gain / 20) - 1, stop == len(tape.pause))

    list(pool.map(add, adders))


def overlap_add(frames):
    """Windowed frames a hop apart, summed: every fourth frame lies beside the last, so four passes place them all."""
    out = np.zeros((len(frames) - 1) * HOP + FRAME)
    for shift in range(FRAME // HOP):
        part = frames[slice(shift, None, FRAME // HOP)]
        out[slice(shift * HOP, shift * HOP + part.size)] += part.reshape(-1)
    return out


class _Adder:
    """One version's writer: the safe version plus the overlap-added change, the last frames' reach carried over."""

    def __init__(self, writer, handle):
        self.writer, self.frames = writer, handle.frames
        self.start = -(FRAME // 2)
        self.tail = np.zeros((FRAME - HOP, handle.channels))

    def add(self, own, spectra, change, last):
        """The block whose samples are `own` (from `start`), its channels' `spectra` moved by `change` (gain less one)."""
        moved = np.stack([overlap_add(np.fft.irfft(spectrum * change, n=FRAME, axis=1) * gains.window()) for spectrum in spectra], axis=1)
        moved[slice(len(self.tail))] += self.tail
        done = len(own) if last else len(change) * HOP
        kept = slice(max(0, -self.start), min(done, self.frames - self.start))
        self.writer.write((own[kept] + moved[kept] / region_blend.WOLA_NORM).astype(np.float32))
        self.tail = moved[done:]
        self.start += done
