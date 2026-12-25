"""The planned hiss versions' gain: where the source holds only hiss, how far the safe version may still come down there.

Everything is read on `region_blend`'s STFT (2048-sample Hann, hop 512) of two mono signals on one timeline: the source
(aligned on the safe version) and the safe version itself. Per scene the source's pauses give the hiss floor's ceiling
and the safe version's pauses the hiss left over the threshold in quiet at the listener's level (`Scene`); per cell the
source's level over its local floor (the 10th percentile of +-3 s, held to 3 dB over that ceiling) tells hiss from
programme. A cell keeps its level from 3.5 dB over the floor up, takes the whole cut at 1 dB and under, and a cell where
the safe version itself stands out of its own residual keeps its level too. The cut never reaches below 1.5 kHz and is
whole from 2.8 kHz.

The numbers are the prototype's that won on 11 of 11 local tapes without a guard trip (2026-12-24,
`docs/configuration.md`, "The planned hiss versions"); none is a setting.
"""

import warnings
from dataclasses import dataclass

import numpy as np
import scipy.ndimage as nd

from .ear import auditory, hiss_pause, pause_metrics
from .region_blend import FRAME, HOP

FULL_CUT_DB, NO_CUT_DB = 1.0, 3.5
OWN_FROM_DB, OWN_KEPT_DB = 6.0, 9.0
MARGIN_DB = 2.0
FADE_HZ = (1500.0, 2800.0)
MIN_CELLS = 12
CEILING = 2.0  # 3 dB over the scene's own pause floor
ANCHOR_SLACK_DB = 1.0
FLOOR_REACH, FLOOR_STEP, FLOOR_PCT = 258, 43, 10
RESIDUAL_STEP, RESIDUAL_BACK, RESIDUAL_AHEAD = 860, 430, 1290
BALANCE_CELLS = (689, 25)
# A scene's ceiling reads from pauses with more than this many frames (about 1 s at 44.1 kHz); its excess matches the ear's 0.5 s.
MIN_PAUSE_FRAMES = 86
SCALE = 2.0 / (FRAME * np.sum(np.hanning(FRAME) ** 2))
WHITE_SECONDS = 20
EPS = 1e-20


@dataclass(frozen=True)
class Strength:
    """One planned hiss version: the most a cell may lose, and how much further than the hiss under the programme the
    pauses may go (None: no limit)."""

    depth_db: float
    slack_db: float | None


@dataclass(frozen=True)
class Scene:
    """One scene's `[first, stop)` frames, its floor ceiling (power per bin), the safe version's residual over the
    threshold in quiet (dB per bin, or None when the scene had too few pause frames), and its own hiss anchor (dB per
    bin) when its pauses came from that scene alone."""

    first: int
    stop: int
    ceiling: np.ndarray
    excess_db: np.ndarray | None
    anchor_db: np.ndarray | None = None


@dataclass(frozen=True)
class Tape:
    """What the gain reads beside the two spectra: the bins' frequencies, the pause frames, the scenes, the tape's own
    hiss anchor (dB per bin, None unread) and the floor percentile's bias on white noise."""

    freqs: np.ndarray
    pause: np.ndarray
    scenes: tuple
    anchor_db: np.ndarray | None
    bias: float


@dataclass(frozen=True)
class Cells:
    """A block's readings: the frames' first index, the source's level over its floor (dB) with and without the tape's
    anchor, the kept share of the cut (1: untouched) and the safe version's power."""

    first: int
    over_db: np.ndarray
    kept: np.ndarray
    power: np.ndarray


def window():
    """`region_blend`'s periodic Hann window."""
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(FRAME) / FRAME)


def spectra(samples):
    """The STFT of `samples`, one frame per hop from its start: `(frames, bins)`."""
    count = 1 + (len(samples) - FRAME) // HOP
    index = np.arange(count)[:, None] * HOP + np.arange(FRAME)[None]
    return np.fft.rfft(samples[index] * window(), axis=1).astype(np.complex64)


def power_of(spectrum):
    """The spectrum's power per cell, scaled so a band's bins sum to its mean square."""
    return (np.abs(spectrum) ** 2 * SCALE).astype(np.float32)


def box(power, frames, bins):
    """`power` averaged over `frames` by `bins` cells."""
    return np.maximum(nd.uniform_filter(power, size=(frames, bins), mode="nearest"), EPS)


def smoothstep(values):
    """0 to 1, flat at both ends."""
    held = np.clip(values, 0, 1)
    return held * held * (3 - 2 * held)


def white_bias(rate):
    """Mean over 10th percentile of the smoothed power of white noise: what the floor's percentile reads low."""
    noise = np.random.default_rng(1).standard_normal(WHITE_SECONDS * rate)
    power = np.abs(spectra(np.pad(noise, (FRAME // 2, FRAME // 2 + HOP)))) ** 2
    return float(power.mean() / np.percentile(box(power, 9, 9)[20:-20], FLOOR_PCT))


def bands(freqs):
    """`(band of each bin, band centres)` on the ear's ERB bands, 50 Hz to 16 kHz."""
    edges = auditory.erb_band_edges(50.0, 16000.0)
    centres = auditory.erb_to_hz((auditory.erb_number(edges[:-1]) + auditory.erb_number(edges[1:])) / 2)
    return auditory.band_index(freqs, edges), centres


def ceiling(rows, paused, bias):
    """A scene's floor ceiling per bin from its smoothed source `rows`: its pauses' median, or without enough pauses the
    5th percentile of all its frames."""
    level = np.median(rows, axis=0) if paused else np.percentile(rows, 5, axis=0) * bias
    return nd.uniform_filter1d(level * CEILING, 15)


def min_level_frames(rate):
    """The fewest STFT frames covering the ear's shortest pause (`pause_metrics.MIN_PAUSE_FRAMES` 20 ms frames) at `rate`."""
    step = max(1, int(pause_metrics.FRAME_S * rate))
    return max(1, pause_metrics.MIN_PAUSE_FRAMES * step // HOP)


def excess(band_rows, freqs, spl_db):
    """The safe version's pause level over the threshold in quiet per bin, from its per-band `band_rows`; None with too
    few pause frames."""
    if len(band_rows) < min_level_frames(round(2.0 * float(freqs[-1]))):
        return None
    index, centres = bands(freqs)
    present = np.isin(np.arange(len(centres)), index)
    level = np.where(present, 10 * np.log10(np.median(band_rows, axis=0) + EPS), -200.0)
    over = level + spl_db + 10 * np.log10(hiss_pause.hiss_weight(centres)) - hiss_pause.quiet_threshold(centres)
    return np.interp(freqs, centres, nd.maximum_filter1d(over, 3)).astype(np.float32)


def local_floor(coarse, bias):
    """The source's floor per cell: the 10th percentile of its smoothed power within 3 s, every half second."""
    centres = np.arange(0, len(coarse), FLOOR_STEP)
    spans = [coarse[slice(max(0, k - FLOOR_REACH), k + FLOOR_REACH + 1, 3)] for k in centres]
    levels = np.array([np.percentile(span, FLOOR_PCT, axis=0) for span in spans], dtype=np.float32)
    place = np.interp(np.arange(len(coarse)), centres, np.arange(len(centres)))
    low = place.astype(int)
    share = (place - low)[:, None].astype(np.float32)
    return (levels[low] * (1 - share) + levels[np.minimum(low + 1, len(centres) - 1)] * share) * bias


def _scene_rows(tape, first, count):
    """`(scene, rows of a block starting at frame first)` of every scene the block meets."""
    for scene in tape.scenes:
        low, high = max(scene.first, first) - first, min(scene.stop, first + count) - first
        if high > low:
            yield scene, slice(low, high)


def _held_floor(tape, first, coarse):
    floor = local_floor(coarse, tape.bias)
    for scene, rows in _scene_rows(tape, first, len(coarse)):
        floor[rows] = np.minimum(floor[rows], scene.ceiling)
    return np.maximum(floor, EPS)


def _over_floor(source, floor, pause):
    """The source's level over `floor` in dB; a pause frame is read on its wider average alone."""
    coarse = box(source, 9, 9)
    level = np.maximum(box(source, 5, 3), coarse)
    level[pause] = coarse[pause]
    return 10 * np.log10(level / floor)


def _scene_anchors(tape, first, count):
    """`(scene.anchor_db, rows)` for every scene in `[first, first + count)` that carries its own anchor."""
    return [(scene.anchor_db, rows) for scene, rows in _scene_rows(tape, first, count) if scene.anchor_db is not None]


def _merged_anchor(tape, count, own):
    """`(count, bins)` anchor combining `tape.anchor_db` with each scene's `(anchor_db, rows)` override."""
    fill = np.nan if tape.anchor_db is None else tape.anchor_db
    base = np.broadcast_to(np.asarray(fill, dtype=np.float32), (count, len(tape.freqs))).copy()
    for anchor_db, rows in own:
        base[rows] = anchor_db[None]
    return base


def _anchor_for(tape, first, count):
    """The anchor (dB per bin) for `count` frames from `first`: a scene's own when set, else `tape.anchor_db`."""
    own = _scene_anchors(tape, first, count)
    if not own:
        return None if tape.anchor_db is None else tape.anchor_db[None]
    return _merged_anchor(tape, count, own)


def _over_anchor(tape, floor, first=0):
    """How far the local floor stands over the hiss anchor past its slack (dB): that much is programme."""
    anchor = None if floor is None else _anchor_for(tape, first, len(floor))
    if anchor is None:
        return 0.0
    over = 10 * np.log10(floor) - anchor - ANCHOR_SLACK_DB
    return np.maximum(np.where(np.isfinite(over), over, 0), 0).astype(np.float32)


def _over_residual(output, over_db, pause):
    """The safe version's cells over its own residual (the median of its hiss-only cells within about 10 s), in dB."""
    level = 10 * np.log10(box(output, 5, 3))
    hiss = np.where((over_db < 3) & ~pause[:, None], 1.0, np.nan)
    found = np.empty_like(level)
    for start in range(0, len(level), RESIDUAL_STEP):
        rows, near = slice(start, start + RESIDUAL_STEP), slice(max(0, start - RESIDUAL_BACK), start + RESIDUAL_AHEAD)
        found[rows] = level[rows] - _residual(level[near] * hiss[near])
    found[pause] = -50.0
    return found


def _residual(cells):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        middle = np.nanmedian(cells[::4], axis=0)
    return nd.median_filter(np.where(np.isfinite(middle), middle, 200), 15)


def drop_small(mask, cells):
    """`mask` without its connected patches of fewer than `cells` cells."""
    labels, count = nd.label(mask)
    if not count:
        return mask
    keep = np.bincount(labels.ravel()) >= cells
    keep[0] = False
    return keep[labels]


def _kept(over_db, own_db):
    """The share of each cell's level that stays whatever the cut: the programme, widened by a cell or two."""
    programme = smoothstep((over_db - FULL_CUT_DB) / (NO_CUT_DB - FULL_CUT_DB))
    programme = np.maximum(programme, smoothstep((own_db - OWN_FROM_DB) / (OWN_KEPT_DB - OWN_FROM_DB)))
    core = np.where(drop_small(programme > 0.3, MIN_CELLS), programme, 0)
    wide = nd.uniform_filter(nd.maximum_filter(core, size=(5, 3)), size=(5, 5), mode="nearest")
    return np.maximum(wide, core)


def cells(tape, first, source, output):
    """The `Cells` of a block of frames from `first`, from the two signals' power."""
    pause = tape.pause[slice(first, first + len(source))]
    floor = _held_floor(tape, first, box(source, 9, 9))
    over_db = _over_floor(source, floor, pause)
    own_db = _over_residual(output, over_db, pause)
    return Cells(first, over_db, _kept(over_db + _over_anchor(tape, floor, first), own_db), output)


def _depth(tape, block, strength):
    """The cut each cell would take as pure hiss (dB): down to `MARGIN_DB` under the threshold, faded in over 1.5-2.8 kHz.

    A scene without a pause reading (`excess_db` None) gets no cut at all.
    """
    wanted = np.zeros(block.over_db.shape, dtype=np.float32)
    for scene, rows in _scene_rows(tape, block.first, len(wanted)):
        if scene.excess_db is not None:
            wanted[rows] = np.clip(scene.excess_db + MARGIN_DB, 0, strength.depth_db)
    low, high = FADE_HZ
    fade = smoothstep(np.log2(np.maximum(tape.freqs, 1) / low) / np.log2(high / low))
    return nd.uniform_filter1d(wanted * fade[None], FLOOR_STEP, axis=0, mode="nearest")


def _balanced(tape, block, depth, slack_db):
    """`depth` with the pauses held to what the hiss under the programme really loses nearby (+-4 s), plus `slack_db`."""
    pause = tape.pause[slice(block.first, block.first + len(depth))]
    hiss = np.where((~pause)[:, None] & (block.over_db < 2.0), block.power, 0)
    left = nd.uniform_filter((hiss * 10 ** (-depth * (1 - block.kept) / 10)).astype(np.float64), size=BALANCE_CELLS, mode="nearest")
    had = nd.uniform_filter(hiss.astype(np.float64), size=BALANCE_CELLS, mode="nearest")
    # A running mean over silence can end a hair under 0.
    left, had = np.maximum(left, 0), np.maximum(had, 0)
    lost = np.where(had > 1e-19, -10 * np.log10((left + 1e-22) / (had + 1e-22)), 0)
    share = nd.uniform_filter1d(pause.astype(np.float32), 9)[:, None]
    return (depth * (1 - share) + np.minimum(depth, lost + slack_db) * share).astype(np.float32)


def gain_db(tape, block, strength):
    """The gain of every cell of `block` in dB: 0 where the programme stands, never above 0."""
    depth = _depth(tape, block, strength)
    if strength.slack_db is not None:
        depth = _balanced(tape, block, depth, strength.slack_db)
    return -(depth * (1 - block.kept)).astype(np.float32)
