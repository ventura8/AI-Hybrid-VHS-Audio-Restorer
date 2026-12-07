"""The threshold and method of cathar's declip (`cathar_declip_threshold_mode`, `cathar_declip_method`).

cathar 0.8.0's `declip --method spade` is A-SPADE (its `--help`: "A-SPADE sparse Gabor reconstruction"); only `-t`
and `--method` are settable, not its sparsity step s, its relaxation r or its stopping epsilon. `-t` is an absolute
level: every sample at or over it is treated as clipped and reconstructed, every one under it is kept. A probe on
synthetic tones clipped at 0.3, 0.5, 0.7 and 0.95 (docs/configuration.md, "Declip Threshold") read:

- `-t` at the plateau's own level: +23.1 to +23.7 dB SDR, no sample under it changed, every clipped sample kept at or
  over it;
- `-t` 0.05 % to 1 % under it: the same gain, but the reliable samples between `-t` and the plateau are rewritten too
  (up to 0.008-0.044 of full scale);
- `-t` 0.05 % over it: nothing changed at all (+0.0 dB).

So `-t` must sit on the plateau: `detected` measures it on the declip's own input (the file the earlier cathar stages
left, whose plateau is the one A-SPADE sees), with the defect map's plateau rule (`defect_levels.clip_events`: runs of
3 or more samples within 0.2 % of the channel's peak, per polarity, with a clip depth), read on each channel scaled
to full scale so that a plateau under the map's 0.5 is found too. The level is the lowest
sample of those runs, `MARGIN` under it (float32 rounding of the written threshold), and of every clipped channel and
polarity the highest, so a side that clips lower is left unrepaired rather than a reliable sample of the higher one
rewritten. A file with no clipped run keeps `cathar_declip_threshold`. `fixed` passes `cathar_declip_threshold`, as
every release has.
"""

import math

import numpy as np

from modules import config, defect_levels

# Relative step under the measured plateau: float32 and the threshold's decimal form round by up to 6e-8; a reliable
# sample within 1e-6 of a plateau is rarer than the clipped ones it would join.
MARGIN = 1e-6
BLOCK = 1 << 20
# A channel peaking under -26 dBFS is not searched: a capture that quiet holds no converter or amplifier clip.
MIN_PEAK = 0.05


def _channel_peaks(path, sf):
    """Each channel's whole-file `(max, -min)`."""
    top = bottom = None
    for block in sf.blocks(str(path), blocksize=BLOCK, dtype="float32", always_2d=True):
        top = block.max(axis=0) if top is None else np.maximum(top, block.max(axis=0))
        bottom = -block.min(axis=0) if bottom is None else np.maximum(bottom, -block.min(axis=0))
    return [] if top is None else list(zip(top.tolist(), bottom.tolist()))


def _channel_levels(data, peaks, offset, channel):
    """The lowest |x| of each clipped run of one channel's block. The channel is read scaled to full scale, so the map's
    rule, which looks only at a channel peaking at `CLIP_MIN_PEAK` (0.5) or more, also finds a plateau at 0.3."""
    gain = 1.0 / max(peaks)
    scaled = np.asarray(data, dtype=np.float64) * gain
    events = defect_levels.clip_events(scaled, (peaks[0] * gain, peaks[1] * gain), offset, (offset, offset + len(data)), channel)
    runs = [np.abs(data[np.arange(event["start"], event["end"]) - offset]) for event in events]
    return [float(np.min(run)) for run in runs]


def _block_levels(block, peaks, offset):
    """The lowest |x| of each clipped run in a block, over the channels peaking at `MIN_PEAK` or more."""
    levels = []
    for channel, channel_peaks in enumerate(peaks):
        if max(channel_peaks) >= MIN_PEAK:
            levels += _channel_levels(block[:, channel], channel_peaks, offset, channel)
    return levels


def measured_level(path):
    """The highest clip plateau of the file at `path` over its channels and polarities, or None without a clipped run."""
    import soundfile as sf

    peaks = _channel_peaks(path, sf)
    levels, offset = [], 0
    for block in sf.blocks(str(path), blocksize=BLOCK, dtype="float32", always_2d=True):
        levels += _block_levels(block, peaks, offset)
        offset += len(block)
    return max(levels) if levels else None


def threshold_for(level):
    """`-t` for a plateau at `level`: `MARGIN` under it, rounded down to 7 decimals, never over 1."""
    return min(1.0, math.floor(level * (1.0 - MARGIN) * 1e7) / 1e7)


def declip_threshold(input_wav):
    """`cathar_declip_threshold`, or with `cathar_declip_threshold_mode: detected` the measured plateau's threshold
    (`cathar_declip_threshold` when the file holds no clipped run or cannot be read)."""
    fixed = config.CATHAR_DECLIP_THRESHOLD
    if config.CATHAR_DECLIP_THRESHOLD_MODE != "detected":
        return fixed
    try:
        level = measured_level(input_wav)
    except (OSError, RuntimeError, ValueError) as exc:
        from modules.utils import log_msg

        log_msg(f"    [Cathar] Declip threshold not measured ({exc}); keeping {fixed}", level="WARNING")
        return fixed
    return fixed if level is None else threshold_for(level)


def declip_command(threshold):
    """cathar's declip arguments at `threshold`, with `cathar_declip_method`."""
    return ["declip", "--method", config.CATHAR_DECLIP_METHOD, "--threshold", str(threshold)]
