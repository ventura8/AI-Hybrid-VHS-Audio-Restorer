"""The pauses the neural stage emptied, on a tape whose other pauses need no fill (`pause_floor_dead_pauses`).

The release fill (`pause_floor_target` 'cluster') leaves a tape alone when 95 % of its quiet frames meet the one level it
aims at. A 50 minute tape met it and kept one 0.4 s pause at -150 dB, where the source held its hiss at -60: digital
silence in the middle of a song (2026-12-28). Such a pause is filled alone, with the source's room tone below 1 kHz
(`pause_floor.room_tone`: no hiss comes back), and nothing else changes but the short fade
at its two edges (under 50 ms, so the tone does not start with a click).
"""

import numpy as np

# A frame is dead when the restored audio sits this far under its own target: far past any denoiser's normal depth.
DEAD_DB = 20.0
# Frames (20 ms each) a dead stretch lasts at least; a shorter dip is not heard as a hole.
MIN_DEAD_FRAMES = 5


def dead_frames(restored, target, quiet):
    """The quiet frames in runs of MIN_DEAD_FRAMES or more whose `restored` level is DEAD_DB or more under `target`; a
    frame with no target (a silent source) is not dead."""
    dead = quiet & (target > 0.0) & (restored <= target * 10.0 ** (-DEAD_DB / 20.0))
    edges = np.flatnonzero(np.diff(np.concatenate(([0], dead.astype(np.int8), [0]))))
    kept = np.zeros(len(dead), dtype=bool)
    for start, stop in edges.reshape(-1, 2):
        kept[start:stop] = stop - start >= MIN_DEAD_FRAMES
    return kept
