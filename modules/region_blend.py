"""Two sample-aligned renders blended by per-region weights in the gain domain (`two_pass_model_switch`,
`two_pass_region_select`).

A waveform crossfade between two renders of the same audio is right only for one correlation: an amplitude fade
(weights summing to one) dips uncorrelated hiss 3 dB mid-fade, an equal-power fade lifts correlated programme 3 dB.
Here both renders are read on one STFT (2048-sample periodic Hann, hop 512) and blended per bin:

- the magnitude is the weighted mean of the renders' magnitudes (equal gain: the weights sum to one). The phase taken
  below is that of the weighted complex mean, and overlap-add of frames whose phases disagree loses some of that
  magnitude, so the level is monotonic only for correlated renders: with uncorrelated renders of equal level it dips
  mid-ramp, by up to 0.84 dB measured (an amplitude fade dips 3 dB there);
- the phase is the phase of the same weighted mean of the complex spectra. At weight 0 it is the incumbent's, at 1 the
  candidate's, and in between it turns continuously; taking one render's phase below 0.5 and the other's above would
  jump every bin's phase at the ramp's middle, where both renders weigh half, and a correlated pair would lose its
  common phase there. Where the weighted mean cancels (opposed phases), the heavier render's phase is taken.

The weights ramp with a raised cosine (`two_pass_blend_ramp_s`, 0.2-1 s, 0.5 s by default) centred on each region's
edge; two regions meeting at one edge cross their ramps, so the weights still sum to one there.

The output is the incumbent plus the overlap-added STFT of the difference between the blend and the incumbent's own
spectrum: a frame whose weights are all 0 contributes exactly 0, so every sample no weighted frame reaches keeps the
incumbent's value, bit for bit. Weights 0 everywhere return the incumbent's file itself.
"""

import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path

import numpy as np
import soundfile as sf

from .channel_match import as_channels
from .hygiene import atomic_target
from .wav_rf64 import sf_format

FRAME = 2048
HOP = FRAME // 4
# The periodic Hann window squared, summed over the four frames covering each sample (analysis times synthesis).
WOLA_NORM = 1.5
CHUNK = HOP * 512
CHUNK_THREADS = 4
RAMP_MIN_S, RAMP_MAX_S, RAMP_DEFAULT_S = 0.2, 1.0, 0.5
EPS = 1e-12


def clamp_ramp(ramp_s):
    """The ramp length in seconds, held to 0.2-1 s."""
    return float(min(max(float(ramp_s), RAMP_MIN_S), RAMP_MAX_S))


def _window():
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(FRAME) / FRAME)).astype(np.float64)


def merged(regions):
    """`regions` (`(start, stop)` samples) sorted, empty ones dropped and touching or overlapping ones joined."""
    out = []
    for start, stop in sorted((int(a), int(b)) for a, b in regions if int(b) > int(a)):
        _extend(out, start, stop)
    return out


def _extend(out, start, stop):
    """`(start, stop)` joined to the last span of `out` when it touches it, else appended."""
    if out and start <= out[-1][1]:
        out[-1] = (out[-1][0], max(out[-1][1], stop))
        return
    out.append((start, stop))


def _rise(x):
    """The raised cosine from 0 (x <= 0) to 1 (x >= 1)."""
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0.0, 1.0))


def _ramp(positions, edge, ramp):
    """The raised cosine rising over `ramp` samples centred on `edge`."""
    return _rise((positions - (edge - ramp / 2.0)) / ramp)


def _region_weight(positions, region, ramp, length):
    """One region's weight: ramps at its edges, none at an edge on the file's start or end."""
    start, stop = region
    up = _ramp(positions, start, ramp) if start > 0 else np.ones_like(positions)
    down = 1.0 - _ramp(positions, stop, ramp) if stop < length else np.ones_like(positions)
    return np.minimum(up, down)


def layer_weights(positions, regions, ramp, length):
    """A layer's weight at `positions` (samples): 1 inside its regions, raised-cosine ramps of `ramp` samples centred on
    each edge, 0 elsewhere."""
    positions = np.asarray(positions, dtype=np.float64)
    weights = np.zeros(len(positions), dtype=np.float64)
    for region in regions:
        weights = np.maximum(weights, _region_weight(positions, region, ramp, length))
    return weights


def frame_weights(centres, layers, ramp, length):
    """`(frames, layers)` weights at the frame centres, each row scaled down to sum at most one."""
    weights = np.stack([layer_weights(centres, layer.regions, ramp, length) for layer in layers], axis=1)
    total = weights.sum(axis=1, keepdims=True)
    return np.where(total > 1.0, weights / np.maximum(total, EPS), weights)


def blend_spectra(base, layers, weights):
    """The gain-domain blend of `base` and `layers` (each `(frames, channels, bins)`) by `weights` `(frames, layers)`."""
    rest = 1.0 - weights.sum(axis=1)
    magnitude = rest[:, None, None] * np.abs(base)
    mix = rest[:, None, None] * base
    for index, spectrum in enumerate(layers):
        weight = weights[:, index][:, None, None]
        magnitude = magnitude + weight * np.abs(spectrum)
        mix = mix + weight * spectrum
    return magnitude * _phase(mix, base, layers, weights)


def _phase(mix, base, layers, weights):
    """The unit phase of the weighted mix; where it cancels, the heaviest source's phase (1 on silence)."""
    heaviest = _heaviest(base, layers, weights)
    fallback = np.where(np.abs(heaviest) > EPS, heaviest / np.maximum(np.abs(heaviest), EPS), 1.0)
    size = np.abs(mix)
    return np.where(size > EPS, mix / np.maximum(size, EPS), fallback)


def _heaviest(base, layers, weights):
    """Per frame, the spectrum of the source with the largest weight (the base where none outweighs it)."""
    rest = 1.0 - weights.sum(axis=1)
    pick = np.argmax(np.concatenate([rest[:, None], weights], axis=1), axis=1)
    stack = [base] + list(layers)
    return np.stack([stack[source][frame] for frame, source in enumerate(pick)])


def read_at(reader, first, count):
    """`count` frames of an open soundfile from `first`, zero-padded before its start and past its end."""
    before = min(count, max(0, -first))
    reader.seek(max(0, min(first + before, reader.frames)))
    data = reader.read(count - before, dtype="float32", always_2d=True)
    return np.pad(data, ((before, count - before - len(data)), (0, 0)))


class ArraySource:
    """A render held in memory, `(samples, channels)`, on the base's timeline."""

    def __init__(self, data):
        self.data = np.asarray(data, dtype=np.float32).reshape(len(data), -1)

    def read(self, first, count):
        """`count` samples from `first`, zero outside the array."""
        out = np.zeros((count, self.data.shape[1]), dtype=np.float32)
        lo, hi = max(0, first), min(len(self.data), first + count)
        if hi > lo:
            head, tail = lo - first, hi - first
            out[head:tail] = self.data[lo:hi]
        return out


@dataclass
class Layer:
    """A candidate render (`source.read(first, count)` on the base's timeline) and the regions it takes."""

    source: object
    regions: list


@dataclass
class _Plan:
    """What every chunk reads: the base, its length and channels, the layers and the ramp in samples."""

    base: object
    length: int
    channels: int
    layers: list
    ramp: float
    # The base is one open file: its chunks are read one at a time.
    lock: object = field(default_factory=threading.Lock)


def blend(base_path, layers, out_path, ramp_s=RAMP_DEFAULT_S):
    """`base_path` with each layer blended in over its regions; returns `out_path`, or `base_path` itself (its bytes
    untouched) when no layer has a region."""
    layers = _usable(layers)
    if not layers:
        return Path(base_path)
    with sf.SoundFile(str(base_path)) as base:
        plan = _Plan(base, base.frames, base.channels, layers, clamp_ramp(ramp_s) * base.samplerate)
        with (
            atomic_target(out_path) as partial,
            sf.SoundFile(
                str(partial), "w", base.samplerate, base.channels, "FLOAT", format=sf_format(base.frames, base.channels)
            ) as writer,
        ):
            for block in _chunks(plan):
                writer.write(block)
    return Path(out_path)


def _usable(layers):
    """The layers with their regions merged, those without any left out."""
    layers = [Layer(layer.source, merged(layer.regions)) for layer in layers]
    return [layer for layer in layers if layer.regions]


def _chunks(plan):
    """The output, chunk by chunk and in order, `CHUNK_THREADS` of them computed at a time."""
    starts = iter(range(0, plan.length, CHUNK))
    with ThreadPoolExecutor(max_workers=CHUNK_THREADS, thread_name_prefix="region-blend") as pool:
        waiting = deque(_queued(pool, plan, start) for start in islice(starts, CHUNK_THREADS))
        while waiting:
            block = waiting.popleft().result()
            waiting.extend(_queued(pool, plan, start) for start in islice(starts, 1))
            yield block


def _queued(pool, plan, start):
    return pool.submit(_chunk, plan, start, min(plan.length, start + CHUNK))


def blend_arrays(base, layers, rate, ramp_s=RAMP_DEFAULT_S):
    """`blend` on arrays: `base` `(samples, channels)` and `Layer`s over `ArraySource`s; returns the blended array."""
    base = np.asarray(base, dtype=np.float32).reshape(len(base), -1)
    layers = _usable(layers)
    if not layers:
        return base
    plan = _Plan(ArraySource(base), len(base), base.shape[1], layers, clamp_ramp(ramp_s) * rate)
    return np.concatenate(list(_chunks(plan)))


def _read_base(plan, first, count):
    if isinstance(plan.base, ArraySource):
        return plan.base.read(first, count)
    with plan.lock:
        return read_at(plan.base, first, count)


def _chunk(plan, start, stop):
    """Output samples `[start, stop)`: the base where no weighted frame reaches, else base plus the blend's difference."""
    first_frame = -((FRAME - 1 - start) // HOP)
    last_frame = (stop - 1) // HOP
    frames = np.arange(first_frame, last_frame + 1)
    weights = frame_weights(frames * HOP + FRAME / 2.0, plan.layers, plan.ramp, plan.length)
    offset = first_frame * HOP
    span = (last_frame - first_frame) * HOP + FRAME
    base = _read_base(plan, offset, span)
    kept = slice(start - offset, stop - offset)
    own = base[kept]
    active = np.flatnonzero(weights.sum(axis=1) > 0.0)
    if not len(active):
        return own
    difference = _difference(plan, (offset, span), base, weights, active)
    return (own.astype(np.float64) + difference[kept]).astype(np.float32)


def _frames(data, active):
    """The windowed STFT of the `active` frames of `data` (hop-aligned at its start): `(frames, channels, bins)`."""
    starts = active * HOP
    index = starts[:, None] + np.arange(FRAME)[None, :]
    framed = np.transpose(data[index], (0, 2, 1)).astype(np.float64)
    return np.fft.rfft(framed * _window(), axis=-1)


def _difference(plan, where, base, weights, active):
    """The overlap-added STFT of (blend - base) over the span `where` = `(offset, length)`, on the active frames."""
    offset, span = where
    own = _frames(base, active)
    others = [_frames(as_channels(layer.source.read(offset, span), plan.channels), active) for layer in plan.layers]
    delta = np.fft.irfft(blend_spectra(own, others, weights[active]) - own, n=FRAME, axis=-1) * _window()
    out = np.zeros((span, plan.channels), dtype=np.float64)
    for row, frame in enumerate(active):
        out[slice(frame * HOP, frame * HOP + FRAME)] += delta[row].T
    return out / WOLA_NORM
