"""Quiet-against-loud frame readings shared by the ear and the measuring scripts.

Moved from `scripts/measure_tradeoff.py` so the app's two-pass analysis can read them
(modules never import scripts).
"""

import numpy as np
import soundfile as sf

from modules.ear import pair_alignment

FRAME = 1024
QUIET_PERCENTILE = 20.0
LOUD_PERCENTILE = 70.0
SPEECH_BAND_HZ = (300.0, 3400.0)
# The metric separates quiet frames from loud ones and reads noise from the first and
# programme from the second. A source whose 20th and 70th percentile frame levels sit within
# this many dB of each other has no such separation to read -- 20 corpus clips have a crest
# factor near 0 dB, a saturated or constant-level track rather than audio -- and on those
# both figures measure nothing: "deviation" reads 17.86 dB against 0.41 everywhere else,
# identically for both modes. They are refused rather than reported.
MIN_DYNAMIC_SPREAD_DB = 3.0


def _mono(path):
    """Reads a file as float32 mono."""
    samples, rate = sf.read(str(path), dtype="float32", always_2d=True)
    return samples.mean(axis=1), rate


def _frames(signal_data):
    """Reshapes into non-overlapping analysis frames."""
    count = len(signal_data) // FRAME
    return signal_data[: count * FRAME].reshape(count, FRAME) if count else None


def _band_energy(block, rate):
    """Energy inside the speech band for one block of frames."""
    spectrum = np.abs(np.fft.rfft(block, axis=1))
    freqs = np.fft.rfftfreq(FRAME, 1.0 / rate)
    band = (freqs >= SPEECH_BAND_HZ[0]) & (freqs <= SPEECH_BAND_HZ[1])
    return float(np.sum(spectrum[:, band] ** 2)) + 1e-20


def measure(source_path, restored_path, align_method=None, align_prior_s=None, with_alignment=False):
    """Returns noise removed (pooled and per-frame median) and programme deviation, all in dB.

    `align_method` and `align_prior_s` (seconds) reach `pair_alignment.align`; with
    `with_alignment` the row also carries the alignment's record under "alignment".
    """
    source, rate = _mono(source_path)
    restored, _rate = _mono(restored_path)
    prior = None if align_prior_s is None else int(round(align_prior_s * rate))
    source, restored, alignment = pair_alignment.align(source, restored, rate, align_method, prior)
    row = trade_readings(source, restored, rate)
    if row is not None and with_alignment:
        row["alignment"] = alignment.as_dict()
    return row


def common_frames(source, restored):
    """Both signals' analysis frames cut to the same count, or None when either has none or the source fewer than eight."""
    source_frames, restored_frames = _frames(source), _frames(restored)
    if source_frames is None or restored_frames is None or len(source_frames) < 8:
        return None
    count = min(len(source_frames), len(restored_frames))
    return source_frames[:count], restored_frames[:count]


def quiet_and_loud(source, restored):
    """`(source frames, restored frames, quiet, loud)` of an aligned pair, None when it has no quiet-to-loud spread to read."""
    frames = common_frames(source, restored)
    if frames is None:
        return None
    level = np.sqrt(np.mean(frames[0] ** 2, axis=1))
    quiet_cut, loud_cut = np.percentile(level, QUIET_PERCENTILE), np.percentile(level, LOUD_PERCENTILE)
    if 20.0 * np.log10((loud_cut + 1e-12) / (quiet_cut + 1e-12)) < MIN_DYNAMIC_SPREAD_DB:
        return None
    quiet, loud = level <= quiet_cut, level >= loud_cut
    return (*frames, quiet, loud) if quiet.any() and loud.any() else None


def trade_readings(source, restored, rate):
    """The trade readings of an aligned pair at `rate`, None when the source has no quiet-to-loud spread."""
    split = quiet_and_loud(source, restored)
    if split is None:
        return None
    source_frames, restored_frames, quiet, loud = split
    # Gain-match on the loud frames so loudness normalisation cannot move either number.
    source_loud = float(np.sqrt(np.mean(source_frames[loud] ** 2))) + 1e-12
    restored_loud = float(np.sqrt(np.mean(restored_frames[loud] ** 2))) + 1e-12
    restored_frames = restored_frames * (source_loud / restored_loud)

    source_quiet = float(np.sqrt(np.mean(source_frames[quiet] ** 2))) + 1e-12
    restored_quiet = float(np.sqrt(np.mean(restored_frames[quiet] ** 2))) + 1e-12
    noise_removed_db = 20.0 * np.log10(source_quiet / restored_quiet)

    deviation_db = abs(10.0 * np.log10(_band_energy(restored_frames[loud], rate) / _band_energy(source_frames[loud], rate)))
    return {
        "noise_removed_db": round(float(noise_removed_db), 3),
        "noise_removed_median_db": round(median_drop_db(source_frames[quiet], restored_frames[quiet]), 3),
        "programme_deviation_db": round(float(deviation_db), 3),
    }


def median_drop_db(source_frames, restored_frames):
    """The median over frames of each frame's level drop in dB: a few hot frames cannot own it as they own the pooled energy."""
    source_rms = np.sqrt(np.mean(np.asarray(source_frames, dtype=np.float64) ** 2, axis=1)) + 1e-12
    restored_rms = np.sqrt(np.mean(np.asarray(restored_frames, dtype=np.float64) ** 2, axis=1)) + 1e-12
    return float(np.median(20.0 * np.log10(source_rms / restored_rms)))
