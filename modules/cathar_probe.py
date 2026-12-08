"""The single-window noise-print search's grid (`modules/cathar.py`, `modules/noiseprint_guard.py`)."""

import numpy as np


def quietest_probe_start(mono, win):
    """The start of the quietest non-silent `win`-sample window on a grid of at most 40 over `mono` (0 when none fits)."""
    max_start = len(mono) - win
    if max_start <= 0:
        return 0
    positions = np.linspace(0, max_start, min(40, max_start + 1), dtype=int)
    best_pos, min_rms = 0, float("inf")
    for pos in positions:
        pos = int(pos)
        end_pos = pos + win
        chunk = mono[pos:end_pos]
        rms = float(np.sqrt(np.mean(chunk**2) + 1e-12))
        if 1e-6 < rms < min_rms:
            best_pos, min_rms = pos, rms
    return best_pos
