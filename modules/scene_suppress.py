"""The reference suppressor held off the scenes its whole-tape print does not fit (`two_pass_scene_suppress`).

A whole-tape render suppresses every scene against one print, and its depth guard (`spectral_suppress.MIN_DEPTH_DB`)
asks once, over the whole tape, whether that print holds programme. A scene can fail the same question alone: where
its loud frames stand close over the print and its own quietest frames are no deeper (a bed of music or ambience under
soft speech), the gain works on the programme itself. A render of that scene alone would not run the suppressor.

With the key on, inside a two-pass render (`analysis_timeline`), pass 1's scenes of one cluster are read together: the
tape's print and the cluster's own quantile print, each against the cluster's loud frames over 300-3000 Hz, as the file
guard reads them. Only when both sit under `MIN_SCENE_DEPTH_DB` is the cluster left as the restoring stage made it. The
gain is eased to 1 over `RAMP_S` centred on the scene cuts, so the render stays one whole-tape pass; every frame of a
kept scene is the suppressor's own output, bit for bit. A cluster pass 1 read as silence has no programme to hold and
keeps the suppressor, as does one too short to learn a print from.
"""

import numpy as np
import soundfile as sf

from . import noiseprint_quantile, spectral_suppress
from .blend_weights import HOP, _frame_count, _read_frames
from .utils import log_msg

# Under the file guard's 23 dB: that line was set on whole files, and a scene of a tape whose print passed it is
# refused only where the reading is clear. On local tape 004 (2026-12-24, the ear's distance per group) the refused
# cluster read 12.0 and 5.3 dB and went from 1.62 (a trip) to 0.71, a win; the next one up read 21.2 and 22.4, and
# holding the suppressor off it would have cost it 30.5 to 240.7.
MIN_SCENE_DEPTH_DB = 18.0
SILENCE = "silence"
RAMP_S = 0.4


class SceneGate:
    """`suppressor` with each frame's gain eased toward 1 by the frame's weight (1 the suppressor's own output)."""

    def __init__(self, suppressor, weights):
        self.suppressor, self.weights, self.frame = suppressor, weights, 0

    def seek(self, frame):
        """The next block starts at `frame`."""
        self.suppressor.seek(frame)
        self.frame = int(frame)

    def apply_pair(self, reference, restored):
        """The block's frames: suppressed, as they came, or between the two across a ramp."""
        gained = self.suppressor.apply_pair(reference, restored)
        rows = np.minimum(np.arange(self.frame, self.frame + len(restored)), len(self.weights) - 1)
        self.frame += len(restored)
        weight = self.weights[rows][:, None, None]
        return np.where(weight >= 1.0, gained, restored + weight * (gained - restored))


def gated(suppressor, reference_wav, noise, timeline):
    """`suppressor` held off the clusters the print does not fit; as it is when it fits them all."""
    weights = frame_weights(reference_wav, noise, timeline)
    return suppressor if weights is None else SceneGate(suppressor, weights)


def frame_weights(reference_wav, noise, timeline):
    """The suppressor's weight per frame of `reference_wav`, 0 inside a refused cluster; None when none is refused."""
    if not timeline.scenes:
        return None
    clusters, rate = frame_clusters(reference_wav, timeline)
    refused = [cluster for cluster in _judged(timeline) if _refused(reference_wav, noise, clusters == cluster, cluster)]
    if not refused:
        return None
    return _ramped(np.where(np.isin(clusters, refused), 0.0, 1.0), rate)


def frame_clusters(reference_wav, timeline):
    """`(the cluster each suppressor frame lies in, the file's rate)`."""
    info = sf.info(str(reference_wav))
    tape = timeline.tape_samples(np.arange(_frame_count(info.frames)) * HOP / float(info.samplerate))
    starts = np.asarray([scene.start for scene in timeline.scenes])
    owner = np.clip(np.searchsorted(starts, tape, side="right") - 1, 0, None)
    return np.asarray([scene.cluster for scene in timeline.scenes])[owner], info.samplerate


def _judged(timeline):
    """The clusters holding programme, in order: those with a scene pass 1 did not route to silence."""
    return sorted({scene.cluster for scene in timeline.scenes if scene.route != SILENCE})


def _refused(reference_wav, noise, mask, cluster):
    """Whether neither the tape's print nor the cluster's own stands `MIN_SCENE_DEPTH_DB` under its loud frames."""
    if not mask.any():
        return False
    own, loud, band = _own_print(reference_wav, mask)
    if own is None:
        return False
    depths = [float(10.0 * np.log10(loud / np.mean(power[band]))) for power in (noise, own)]
    if max(depths) >= MIN_SCENE_DEPTH_DB:
        return False
    log_msg(
        f"    [Reference Suppress] Held off scene cluster {cluster}: the tape's print sits {depths[0]:.1f} dB under its loud "
        f"frames and its own {depths[1]:.1f} dB, both under {MIN_SCENE_DEPTH_DB:.0f}: they hold programme."
    )
    return True


def _own_print(reference_wav, mask):
    """`(quantile print, loud level, band)` of the frames in `mask`, read as `spectral_suppress.reference_noise` reads a
    file; `(None, None, None)` under the print's minimum of live windows."""
    print_acc = noiseprint_quantile.MovingQuantile(
        bins=spectral_suppress.FRAME // 2 + 1, smooth=spectral_suppress.QUANTILE_SMOOTH_FRAMES, scale=10.0
    )
    levels, band = [], None
    with sf.SoundFile(str(reference_wav)) as source:
        band = _depth_band(source.samplerate)
        for first, last in _blocks(mask):
            power, live = spectral_suppress.frame_powers(_read_frames(source, first, last, source.frames))
            live = live & mask[first:last]
            print_acc.add(power, live)
            levels.append(power[live][:, band].mean(axis=1))
    if print_acc.windows < noiseprint_quantile.MIN_WINDOWS:
        return None, None, None
    own = print_acc.quantile(spectral_suppress.QUANTILE) * 10.0 ** (spectral_suppress.QUANTILE_BIAS_DB / 10.0) + spectral_suppress.EPS
    return own, float(np.percentile(np.concatenate(levels), spectral_suppress.DEPTH_LOUD_PERCENTILE)), band


def _depth_band(rate):
    """The bins the depth is read over."""
    freqs = np.fft.rfftfreq(spectral_suppress.FRAME, 1.0 / rate)
    return (freqs >= spectral_suppress.DEPTH_BAND_HZ[0]) & (freqs < spectral_suppress.DEPTH_BAND_HZ[1])


def _blocks(mask):
    """`(first, last)` frame blocks over the span `mask` reaches."""
    inside = np.flatnonzero(mask)
    for first in range(int(inside[0]), int(inside[-1]) + 1, spectral_suppress.BLOCK_FRAMES):
        yield first, min(first + spectral_suppress.BLOCK_FRAMES, int(inside[-1]) + 1)


def _ramped(weights, rate):
    """`weights` with each step a raised cosine `RAMP_S` long, centred on the cut."""
    half = max(1, int(round(RAMP_S * rate / HOP / 2.0)))
    kernel = np.hanning(2 * half + 3)[1:-1]
    padded = np.pad(weights, half, mode="edge")
    eased = np.convolve(padded, kernel / kernel.sum(), mode="valid")
    # A window all ones sums to one only to rounding: snapped, so a kept frame stays the suppressor's own.
    return np.where(eased > 1.0 - 1e-9, 1.0, np.clip(eased, 0.0, 1.0))
