"""One 16 kHz span on disk and the hum evidence `hum_subtract` reads from it."""

import numpy as np
import soundfile as sf

from modules import defect_span_apply, hum_subtract

RATE = 16000


def time_axis(seconds):
    return np.arange(int(seconds * RATE)) / RATE


def noise(seconds, seed=1):
    return 0.003 * np.random.default_rng(seed).standard_normal(int(seconds * RATE))


def span_evidence(tmp_path, audio):
    """The span's file, the span (50 Hz mains) and its evidence read directly."""
    path = tmp_path / "span.wav"
    sf.write(path, audio, RATE, subtype="FLOAT")
    span = defect_span_apply.Span(0, len(audio), (0,), meta={"mains_hz": 50.0})
    with sf.SoundFile(str(path)) as source:
        return path, span, hum_subtract._span_evidence(source, span, None)
