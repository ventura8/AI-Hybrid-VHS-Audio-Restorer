"""Surgical notches only where pass 1 hears their tone (`two_pass_notch_spans`, off).

APL notches the higher mains harmonics ahead of its neural stage (`processing._pre_denoise_surgical_step`, Q-30
bandrejects) and the mains fundamental and the CRT whistle after it (`processing._post_denoise_cleanup_step`), on the
whole render. Where the tape holds no hum or whistle a notch only costs programme: a Q-30 notch rings into the gaps
after speech (`modules/notch_ring_guard.py`: 332 of SOTI's 3,740 quietest frames lifted 10 dB or more) and takes the
programme's own partials at its frequency.

With the key on, two-pass hands each render the tape's hum and whistle events (`defect_spans`: pass 1's hum excess and
whistle line readings, per 4 s span) under `strategy["notch_span_map"]` (`modules/two_pass_maps.py`), on the render's
own timeline. Each notch's output is then kept only inside its tone's spans widened by MARGIN_S, and the source
elsewhere, joined in the gain domain: out = source + w * (notched - source), w rising and falling over RAMP_S on a raised
cosine, so no seam is cut into the waveform. The mains notches follow the `hum` spans, the CRT notch the `whistle`
spans; the post-denoise cleanup runs its two parts one after the other so each is gated by its own tone. Where w is 0
the source passes to the bit, where it is 1 the notch's output does. A kind with no span is not rendered at all
(`skips`): its gated output would be the source, so the source itself is handed on.

A render without the map (the key off, or a one-scene tape's single pass, which two-pass does not plan) keeps the whole
notch, byte for byte. A map with no event of a kind leaves that notch out of the render. The pre-conditioning graph's
mains and CRT notches are gated the same way (`modules/notch_spans_pre.py`); its enclosure resonance notch, which pass 1
does not read, still runs whole.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

try:
    import soundfile as sf
except ImportError:
    sf = None

from . import config as cfg
from . import defect_span_apply
from .hygiene import atomic_target
from .memory_guard import reraise_unrecoverable
from .stage_names import stage_output
from .utils import is_valid_audio, log_msg
from .wav_rf64 import sf_format

MAP_KEY = "notch_span_map"
KINDS = ("hum", "whistle")
# A tone's span widened this far each side, so the ramps sit outside the span pass 1 read (per 4 s span, so its edges
# are already coarse) and the notch is whole across every sample of it.
MARGIN_S = 0.5
# The raised-cosine ramp between the source and the notch's output (inside the asked-for 50-200 ms).
RAMP_S = 0.1
BLOCK_SAMPLES = 1 << 20
STAGE_FAILURES = (OSError, RuntimeError, ValueError, MemoryError)


def span_map(strategy):
    """The notch span map the strategy carries (shifted like the defect map), or None without one or with the key off."""
    if not cfg.TWO_PASS_NOTCH_SPANS or not isinstance(strategy, dict) or strategy.get(MAP_KEY) is None:
        return None
    return defect_span_apply.load({**strategy, "defect_map": strategy[MAP_KEY]})


def active(strategy):
    """Whether the notches of this render are gated by spans."""
    return span_map(strategy) is not None


def _rise(distance, ramp):
    """Raised-cosine weight at `distance` samples inside an edge: 0 at the edge's outer end, 1 `ramp` samples in."""
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(distance / ramp, 0.0, 1.0))


def trapezoid(positions, low, high, ramp):
    """Weights at `positions`: 1 on [low, high), falling to 0 over `ramp` samples outside each end."""
    before = _rise(positions - (low - ramp), ramp)
    after = _rise((high - 1 + ramp) - positions, ramp)
    return np.minimum(before, after)


def widened(found, rate, length, margin_s=MARGIN_S):
    """The spans widened by `margin_s` each side, within the file."""
    margin = int(round(margin_s * rate))
    return [(max(0, span.start - margin), min(length, span.end + margin), span.channels) for span in found]


def block_weights(spans, start, count, channels, ramp):
    """Per-sample weights (count, channels) for samples [start, start + count): the largest of the spans' trapezoids."""
    positions = np.arange(start, start + count, dtype=np.float64)
    weights = np.zeros((count, channels))
    for low, high, covered in spans:
        if high + ramp <= start or low - ramp >= start + count:
            continue
        shape = trapezoid(positions, low, high, ramp)
        for channel in covered:
            weights[:, channel] = np.maximum(weights[:, channel], shape)
    return weights


class NotchAlignmentError(ValueError):
    """The notch output cannot replace the source on its timeline."""


def gate(source_wav, notched_wav, target_wav, spans, ramp):
    """Writes source + w * (notched - source) into `target_wav`, streamed; returns the target.

    Raises ValueError when the two files differ in length or channel count.
    """
    with (
        sf.SoundFile(str(source_wav)) as source,
        sf.SoundFile(str(notched_wav)) as notched,
    ):
        if (source.frames, source.channels) != (notched.frames, notched.channels):
            raise NotchAlignmentError(f"the notch's output does not line up with its input ({notched.frames} vs {source.frames} frames)")
        with (
            atomic_target(target_wav) as partial,
            sf.SoundFile(
                str(partial), "w", notched.samplerate, notched.channels, "FLOAT", format=sf_format(notched.frames, notched.channels)
            ) as out,
        ):
            _write_blocks(source, notched, out, spans, ramp)
    return Path(target_wav)


def _write_blocks(source, notched, out, spans, ramp):
    for start in range(0, source.frames, BLOCK_SAMPLES):
        dry = source.read(BLOCK_SAMPLES, dtype="float32", always_2d=True).astype(np.float64)
        wet = notched.read(BLOCK_SAMPLES, dtype="float32", always_2d=True).astype(np.float64)
        weights = block_weights(spans, start, len(dry), source.channels, ramp)
        out.write((dry + weights * (wet - dry)).astype(np.float32))


def _spans_for(defect_map, kind, wav):
    """The kind's spans in `wav`'s samples, widened, and the ramp in samples."""
    info = sf.info(str(wav))
    found = defect_span_apply.spans(defect_map, kind, info.samplerate, info.frames, info.channels)
    return widened(found, info.samplerate, info.frames), max(1, int(round(RAMP_S * info.samplerate)))


def _target_for(notched_wav, kind, spans):
    """The gated file beside the notch's output, named after it and its spans."""
    digest = hashlib.sha256(json.dumps([kind, MARGIN_S, RAMP_S, [list(span[:2]) + list(span[2]) for span in spans]]).encode()).hexdigest()[
        :12
    ]
    notched_wav = Path(notched_wav)
    return stage_output(notched_wav.parent, f"notchspans_{kind}_{digest}", notched_wav)


def apply_when_enabled(source_wav, notched_wav, strategy, kind):
    """The notch's output kept only inside `kind`'s spans, when the render carries a notch span map and the notch ran;
    else `notched_wav`. A mismatched notch falls back to the source, other gating failures to the whole notch."""
    defect_map = span_map(strategy)
    if defect_map is None or sf is None or Path(notched_wav) == Path(source_wav):
        return notched_wav
    try:
        return _gated(source_wav, notched_wav, defect_map, kind)
    except STAGE_FAILURES as exc:
        return _fallback(source_wav, notched_wav, kind, exc)


def _fallback(source_wav, notched_wav, kind, exc):
    """Keep the whole notch unless it failed the alignment check."""
    reraise_unrecoverable(exc)
    log_msg(f"    [Notch Spans] Gating the {kind} notch skipped: {exc}", level="WARNING")
    return source_wav if isinstance(exc, NotchAlignmentError) else notched_wav


def skips(source_wav, strategy, kind):
    """Whether the render's `kind` notch would be kept nowhere: the map is on and holds no span of the kind, so the
    gated output is the source to the bit and the notch need not be rendered. False when unsure."""
    defect_map = span_map(strategy)
    if defect_map is None or sf is None:
        return False
    try:
        return not _spans_for(defect_map, kind, source_wav)[0]
    except STAGE_FAILURES as exc:
        reraise_unrecoverable(exc)
        return False


def _gated(source_wav, notched_wav, defect_map, kind):
    spans, ramp = _spans_for(defect_map, kind, source_wav)
    if not spans:
        return source_wav
    target = _target_for(notched_wav, kind, spans)
    if not is_valid_audio(target):
        gate(source_wav, notched_wav, target, spans, ramp)
        log_msg(f"    [Notch Spans] The {kind} notch kept inside {len(spans)} span(s) of pass 1's {kind}, the source elsewhere.")
    return target
