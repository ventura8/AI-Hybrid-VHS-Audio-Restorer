"""The pause windows cathar's stitched noise print is learned from (`cathar._stitched_picks`), streamed from the file."""

import numpy as np
import soundfile as sf

# A pause on a dialogue tape is short: a single 4 s window rarely fits inside one, so it
# carries speech and the print learns sibilance (measured on a 134 s tape: the quietest 4 s
# sat 12 dB above the quietest 0.75 s, correlated 0.86 with the loud frames in the speech
# band, and the subtraction took 6 dB more off speech at 8-12 kHz). A single 0.75 s window
# is a pause but too short to average the hiss. So on a tape the print is stitched from
# several 0.75 s pauses spread across the quietest fifth of the windows: the shape of a
# pause, the level of the typical floor, the length to average it.
NOISEPRINT_WINDOW_S = 0.75
NOISEPRINT_HOP_S = 0.25
NOISEPRINT_LEVEL_SHARE = 0.2
NOISEPRINT_CROSSFADE_S = 0.01


def _window_levels(wav_path, hop_frames, window_hops):
    """RMS of every window (window_hops hops long) at hop spacing, streamed from the file."""
    energies = []
    with sf.SoundFile(str(wav_path)) as handle:
        for block in handle.blocks(blocksize=hop_frames * 240, dtype="float32", always_2d=True):
            mono = block.mean(axis=1)
            frames = len(mono) // hop_frames
            energies.extend(np.mean(mono[: frames * hop_frames].reshape(frames, hop_frames) ** 2, axis=1).tolist())
    energies = np.asarray(energies, dtype=np.float64)
    if len(energies) < window_hops:
        return np.zeros(0), np.zeros(0, dtype=int)
    summed = np.convolve(energies, np.ones(window_hops), mode="valid")
    return np.sqrt(summed / window_hops), np.arange(len(summed)) * hop_frames


def _pick_pause_windows(levels, starts, window_frames, count, level_share=NOISEPRINT_LEVEL_SHARE):
    """Starts of `count` non-overlapping windows spread evenly by level over the quietest share."""
    if len(levels) == 0:
        return []
    picked = _quietest_non_overlapping(levels, starts, window_frames, level_share)
    if not picked:
        return []
    by_level = sorted(picked, key=lambda s: levels[int(np.searchsorted(starts, s))])
    chosen = np.linspace(0, len(by_level) - 1, min(count, len(by_level))).astype(int)
    return sorted(by_level[k] for k in chosen)


def _quietest_non_overlapping(levels, starts, window_frames, level_share):
    """Starts of the windows within the quietest share, quietest first, each at least a window apart."""
    cut = np.percentile(levels, level_share * 100.0)
    order = [int(k) for k in np.argsort(levels, kind="stable") if levels[k] <= cut]
    picked = []
    for k in order:
        if _clear_of(int(starts[k]), picked, window_frames):
            picked.append(int(starts[k]))
    return picked


def _clear_of(start, picked, window_frames):
    return all(abs(start - j) >= window_frames for j in picked)


def _stitch_windows(wav_path, starts, window_frames, crossfade_frames):
    """Concatenates the windows with short crossfades so the seams add no click to the print."""
    ramp = np.linspace(0.0, 1.0, crossfade_frames, dtype=np.float32)[:, None]
    out = None
    for start in starts:
        seg, _rate = sf.read(str(wav_path), dtype="float32", start=start, frames=window_frames, always_2d=True)
        if out is None:
            out = seg.copy()
            continue
        out[-crossfade_frames:] = out[-crossfade_frames:] * (1.0 - ramp) + seg[:crossfade_frames] * ramp
        out = np.concatenate([out, seg[crossfade_frames:]])
    return out
