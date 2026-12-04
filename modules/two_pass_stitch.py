"""Two-pass stitching (`modules/two_pass.py`): a group's padded source file, the renders' loud level, the scenes'
renders joined in tape order with a crossfade at each seam, and the incumbent cut at a group's pieces.

`modules.two_pass` re-exports every name here; the crossfade (`_blend`) and the block size (`BLOCK`) are read through it,
so a caller that sets them there still reaches the stitch.
"""

from dataclasses import dataclass
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from . import config as cfg
from . import two_pass_grid
from .two_pass_maps import pad_bounds as _pad_bounds
from .wav_rf64 import sf_format

BLOCK = 1 << 18
LEVEL_FRAME = 1024
LOUD_PERCENTILE = 70.0
MAX_GAIN_DB = 12.0
SILENT_DB = -90.0


def _tp():
    """`modules.two_pass`, imported late: it imports this module (and its names stay the ones tests patch)."""
    from . import two_pass

    return two_pass


def write_group_source(original, group, folder, pad):
    """The group's padded scenes joined into `folder/source.wav`; records each piece's `(lo, hi, offset)`."""
    path = folder / "source.wav"
    info = sf.info(str(original))
    group.pieces, offset = [], 0
    with (
        sf.SoundFile(str(original)) as reader,
        sf.SoundFile(str(path), "w", info.samplerate, info.channels, "FLOAT", format=sf_format(info.frames, info.channels)) as writer,
    ):
        for scene in group.scenes:
            lo, hi = _pad_bounds(scene, pad, info.frames)
            _copy_frames(reader, writer, lo, hi - lo)
            group.pieces.append((lo, hi, offset))
            offset += hi - lo
    return path


def loud_level_db(path):
    """The mean-square level (dB) of the loud frames (>= p70 of 1024-sample frame power) of `path`'s mono mix, streamed."""
    powers = []
    with sf.SoundFile(str(path)) as handle:
        for block in handle.blocks(blocksize=LEVEL_FRAME * 256, dtype="float32", always_2d=True):
            mono = block.mean(axis=1)
            count = len(mono) // LEVEL_FRAME
            powers.append(np.mean(mono[: count * LEVEL_FRAME].reshape(count, LEVEL_FRAME).astype(np.float64) ** 2, axis=1))
    power = np.concatenate(powers) if powers else np.zeros(0)
    if not len(power):
        return None
    loud = power[power >= np.percentile(power, LOUD_PERCENTILE)]
    return float(10.0 * np.log10(np.mean(loud) + 1e-20))


def level_gain(source, restored):
    """The amplitude gain that puts `restored`'s loud frames at `source`'s level (1 when either is unreadable).

    `source` is the level reference: the group's source without an incumbent, the incumbent's span with one (`gate`).

    Each engine (and its neural stage's own normalisation) leaves a group at its own level; the single pass has one
    level for the tape, so the groups are each brought to their source's before the seams are joined (the ear read
    the level ride 1.6-2.6 LU up on the Tata tapes without it, 2026-12-01).
    """
    source_db, restored_db = loud_level_db(source), loud_level_db(restored)
    if source_db is None or restored_db is None or restored_db < SILENT_DB:
        return 1.0
    gain_db = float(np.clip(source_db - restored_db, -MAX_GAIN_DB, MAX_GAIN_DB))
    return float(10.0 ** (gain_db / 20.0))


def _render_rate(groups):
    """The stitch's rate: group 0's render's (each group is read through its own rate and resampled to it)."""
    return sf.info(str(groups[0].renders[groups[0].engine])).samplerate


def _piece_of(group, scene):
    index = group.scenes.index(scene)
    return group.pieces[index]


def _read_span(group, scene, start, stop, rate_in, rate_out):
    """Tape samples `[start, stop)` (at `rate_in`) of `scene`'s render, at `rate_out`, as `(n, channels)`.

    The positions are mapped through the render's own rate (a kept span is the incumbent's cut, at the incumbent's
    rate) on the stitch's one grid (`two_pass_grid`: the count is the output's, the start the scene's anchor). When
    the render's rate is not `rate_out`, the span is read with a margin on both sides on the whole render's resampling
    grid and trimmed, so consecutive blocks and seams equal one resample of the whole render (resampling
    each block alone put the filter's edge transients, clicks, at every block boundary).
    """
    lo, _hi, offset = _piece_of(group, scene)
    first, count = two_pass_grid.render_span(offset - lo, scene.start, (start, stop), (rate_in, rate_out))
    with sf.SoundFile(str(group.renders[group.engine])) as handle:
        data = _resampled_read(handle, first, count, rate_out)
    return data * np.float32(group.gain)


def _resampled_read(handle, first, count, rate_out):
    """`count` samples from `first` of `handle`'s render resampled (as a whole) to `rate_out`, zero past its ends."""
    own = handle.samplerate
    if own == rate_out:
        return _read_at(handle, first, count)
    common = gcd(own, rate_out)
    up, down = rate_out // common, own // common
    margin = _margin_periods(up, down)
    base = first // up - margin
    native = _read_at(handle, base * down, (first + count) * down // up + 1 + margin * down - base * down)
    skip = first - base * up
    return _fit(resample_poly(native, up, down, axis=0, padtype="line").astype(np.float32)[skip:], count)


def _margin_periods(up, down):
    """Whole resampling periods (`down` native samples each) covering twice `resample_poly`'s filter half-length."""
    half_native = 10 * max(up, down) / up
    return int(np.ceil(2 * half_native / down)) + 1


def _fit(data, count):
    """`data` cut or zero-padded to `count` frames."""
    return np.pad(data[:count], ((0, max(0, count - len(data))), (0, 0)))


def _render_pos(shift, tape, rate_in, rate_out):
    """The render sample of tape sample `tape` in a piece `shift` samples from the render's start: whole spans and
    their blocks round the same positions, so blocks never drift when the render's rate is not the tape's."""
    return int(round((shift + tape) * rate_out / rate_in))


def _as_channels(data, channels):
    if data.shape[1] == channels:
        return data
    return np.repeat(data.mean(axis=1, keepdims=True), channels, axis=1)


def _fade(count):
    """The raised-cosine weights `(outgoing, incoming)` over `count` samples; they sum to one."""
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(count) + 0.5) / max(count, 1))
    return (1.0 - ramp)[:, None], ramp[:, None]


def correlation(out_part, in_part):
    """The two renders' normalised correlation over the crossfade window, clipped to [0, 1]; 1 when either is silent."""
    energy = float(np.sum(out_part * out_part)) * float(np.sum(in_part * in_part))
    if energy <= 0.0:
        return 1.0
    return min(1.0, max(0.0, float(np.sum(out_part * in_part)) / np.sqrt(energy)))


def adaptive_fade(count, r):
    """The raised-cosine weights scaled so the blend's expected power stays constant for renders correlated `r`.

    With weights a and b and equal-power sides, the blend's power is a^2 + b^2 + 2rab; dividing both by its root keeps
    it at one. At r = 1 the weights sum to one (`_fade`, unchanged); at r = 0 they are the equal-power fade, which lifts
    the middle 3 dB where the amplitude fade dips uncorrelated hiss by as much.
    """
    fade_out, fade_in = _fade(count)
    return _scaled(fade_out, fade_in, r)


def _scaled(fade_out, fade_in, r):
    gain = 1.0 / np.sqrt(fade_out**2 + fade_in**2 + 2.0 * r * fade_out * fade_in)
    return fade_out * gain, fade_in * gain


def _blend(out_part, in_part):
    """The crossfade of two equal-length parts: `two_pass_seam_fade` `linear` (amplitude) or `adaptive`."""
    count = len(out_part)
    if cfg.TWO_PASS_SEAM_FADE == "adaptive":
        fade_out, fade_in = adaptive_fade(count, correlation(out_part, in_part))
    else:
        fade_out, fade_in = _fade(count)
    return out_part * fade_out + in_part * fade_in


@dataclass
class Plan:
    """The ordered scenes, the group each belongs to, the tape's rate and the render rate."""

    scenes: list
    stops: list
    owner: dict
    rate_in: int
    rate_out: int
    channels: int


def _half_fade(plan, index, pad):
    """Half the crossfade at the seam before scene `index`, in tape samples (no wider than the scenes or the padding)."""
    if index == 0:
        return 0
    want = int(cfg.TWO_PASS_CROSSFADE_S * plan.rate_in / 2)
    before, after = plan.scenes[index - 1].start, plan.scenes[index].start
    return max(0, min(want, pad, (plan.stops[index - 1] - before) // 2, (plan.stops[index] - after) // 2))


def _write_scene(writer, plan, index, pad):
    """Scene `index` without its fades, then the crossfade into the next scene."""
    scene = plan.scenes[index]
    head = _half_fade(plan, index, pad)
    tail = _half_fade(plan, index + 1, pad) if index + 1 < len(plan.scenes) else 0
    stop = plan.stops[index]
    _copy(writer, plan, scene, scene.start + head, stop - tail)
    if tail:
        nxt = plan.scenes[index + 1]
        out_part = _span(plan, scene, stop - tail, stop + tail)
        in_part = _span(plan, nxt, nxt.start - tail, nxt.start + tail)
        count = min(len(out_part), len(in_part))
        writer.write(_tp()._blend(out_part[:count], in_part[:count]))


def _span(plan, scene, start, stop):
    return _as_channels(_read_span(plan.owner[id(scene)], scene, start, stop, plan.rate_in, plan.rate_out), plan.channels)


def _copy(writer, plan, scene, start, stop):
    for block_start in range(start, stop, _tp().BLOCK):
        writer.write(_span(plan, scene, block_start, min(stop, block_start + _tp().BLOCK)))


def stitch(groups, rate_in, total, out_path, pad):
    """The scenes' renders joined in tape order, crossfaded at each seam; the last scene runs to the tape's end."""
    scenes = _ordered_scenes(groups)
    stops = [scene.stop for scene in scenes[:-1]] + [total]
    plan = Plan(scenes, stops, _owners(groups), rate_in, _render_rate(groups), _render_channels(groups))
    rate_out, channels = plan.rate_out, plan.channels
    frames = total * rate_out // max(1, rate_in)
    with sf.SoundFile(str(out_path), "w", rate_out, channels, "FLOAT", format=sf_format(frames, channels)) as writer:
        for index in range(len(scenes)):
            _write_scene(writer, plan, index, pad)
    return out_path


def _ordered_scenes(groups):
    """Every group's scenes in tape order."""
    return sorted((scene for group in groups for scene in group.scenes), key=lambda scene: scene.start)


def _owners(groups):
    """The group of each scene, keyed by the scene's id."""
    return {id(scene): group for group in groups for scene in group.scenes}


def _render_channels(groups):
    """The widest channel count among the groups' renders."""
    return max(sf.info(str(group.renders[group.engine])).channels for group in groups)


def cut_incumbent(incumbent_wav, group, path, rate_in):
    """The incumbent render cut at `group.pieces` (tape samples at `rate_in`) into `path`, in the group file's layout.

    Each piece starts at render sample `round(offset * rate_out / rate_in)` of the cut, the position `stitch` reads it
    from, so the span stitches exactly like a group render.
    """
    with sf.SoundFile(str(incumbent_wav)) as reader:
        rate_out, channels = reader.samplerate, reader.channels
        with sf.SoundFile(str(path), "w", rate_out, channels, "FLOAT", format=sf_format(reader.frames, channels)) as writer:
            for lo, hi, offset in group.pieces:
                count = _render_pos(offset, hi - lo, rate_in, rate_out) - _render_pos(offset, 0, rate_in, rate_out)
                _copy_at(reader, writer, _render_pos(0, lo, rate_in, rate_out), count)
    return path


def _copy_frames(reader, writer, first, count):
    """`count` frames of `reader` from `first` written to `writer` in blocks of `BLOCK` (never a whole piece at once)."""
    reader.seek(first)
    for start in range(0, count, _tp().BLOCK):
        writer.write(reader.read(min(_tp().BLOCK, count - start), dtype="float32", always_2d=True))


def _copy_at(reader, writer, first, count):
    """`_read_at(reader, first, count)` written to `writer` in blocks of `BLOCK`, sample for sample."""
    for start in range(0, count, _tp().BLOCK):
        writer.write(_read_at(reader, first + start, min(_tp().BLOCK, count - start)))


def _read_at(reader, first, count):
    """`count` frames of `reader` from `first`, zero-padded before its start and past its end."""
    before = min(count, max(0, -first))
    reader.seek(max(0, min(first + before, reader.frames)))
    data = reader.read(count - before, dtype="float32", always_2d=True)
    return np.pad(data, ((before, count - before - len(data)), (0, 0)))
