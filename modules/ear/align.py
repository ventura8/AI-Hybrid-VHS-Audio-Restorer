"""Mono reads, lag removal and gain matching for a source/output pair.

Moved from `scripts/score_reference.py` so the app's ear readings can pair audio.
"""

import numpy as np
import soundfile as sf

from modules.ear import pair_alignment


def _to_mono(samples):
    """Downmixes to mono; the defects under test are not stereo-specific."""
    return samples.mean(axis=1) if samples.ndim > 1 else samples


def _read_mono(path):
    """Reads a WAV as float32 mono."""
    samples, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    return _to_mono(samples), sample_rate


def _align(reference, estimate, rate=pair_alignment.NATIVE_RATE, method=None, prior_lag=None):
    """Removes the residual time offset the sync stage can leave behind; returns both signals and the lag applied.

    `method` names the aligner (`pair_alignment.ALIGN_METHODS`; None: `AI_RESTORE_ALIGN_METHOD`
    or the default). When the default aligner abstains the pair is trimmed at `prior_lag`
    (0 without one); `pair_alignment.align` returns the full record.
    """
    reference, estimate, alignment = pair_alignment.align(reference, estimate, rate, method, prior_lag)
    return reference, estimate, alignment.applied_lag


def _match_gain(reference, estimate):
    """Rescales the estimate onto the reference so every metric ignores level."""
    scale = float(np.dot(estimate, reference)) / (float(np.dot(estimate, estimate)) + 1e-12)
    return estimate * scale
