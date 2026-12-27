"""Long defect-map spans repaired block by block: bounded memory, short spans byte for byte as before."""

import numpy as np
import pytest
import soundfile as sf

from modules import defect_span_apply

RATE = 1000


def _write(path, seconds, channels=2, seed=0):
    audio = np.random.default_rng(seed).normal(0, 0.1, (int(seconds * RATE), channels)).astype(np.float32)
    sf.write(path, audio, RATE, subtype="FLOAT")
    return audio


def _reference(audio, span, estimate, context):
    """The single-read repair as it ran before blocks (the whole span and its context in one float64 array)."""
    out = audio.astype(np.float64)
    low, high = max(0, span.start - context), min(len(out), span.end + context)
    block = out[low:high].copy()
    start, end = span.start - low, span.end - low
    weights = defect_span_apply.edge_ramp(end - start, RATE)
    for channel in span.channels:
        found = estimate(block[:, channel], start, end, RATE, span)
        if found is not None:
            out[slice(span.start, span.end), channel] = block[start:end, channel] - weights * found
    return out.astype(np.float32)


def _half(signal, start, end, _rate, _span):
    return 0.5 * signal[start:end]


@pytest.mark.parametrize("length", [10, 255, 1000])
def test_ramp_slice_matches_edge_ramp(length):
    """Every slice of the ramp equals the whole ramp's."""
    whole = defect_span_apply.edge_ramp(length, RATE)
    for low, high in ((0, length), (0, length // 3), (length // 3, length), (length // 4, length // 2)):
        assert np.array_equal(defect_span_apply.ramp_slice(length, RATE, low, high), whole[low:high])


def test_short_span_keeps_the_single_read_bytes(tmp_path):
    """A span of 60 s or less is repaired whole: the output matches the single-read reference byte for byte."""
    audio = _write(tmp_path / "in.wav", 90.0)
    span = defect_span_apply.Span(5000, 65000, (0,))
    assert defect_span_apply.patch(tmp_path / "in.wav", tmp_path / "out.wav", [span], _half, 500) == 1
    out = sf.read(tmp_path / "out.wav", dtype="float32", always_2d=True)[0]
    assert np.array_equal(out, _reference(audio, span, _half, 500))


def test_long_span_reads_bounded_blocks_and_matches_a_linear_estimate(tmp_path):
    """A 200 s span reads blocks of 60 s plus overlap and context; a position-free estimate matches the whole read."""
    audio = _write(tmp_path / "in.wav", 240.0)
    span = defect_span_apply.Span(10000, 210000, (0, 1))
    seen = []

    def estimate(signal, start, end, rate, found_span):
        seen.append(len(signal))
        return _half(signal, start, end, rate, found_span)

    assert defect_span_apply.patch(tmp_path / "in.wav", tmp_path / "out.wav", [span], estimate, 500) == 1
    out = sf.read(tmp_path / "out.wav", dtype="float32", always_2d=True)[0]
    assert ((max(seen) <= (60 + 1) * RATE + 2 * 500), bool(np.allclose(out, _reference(audio, span, _half, 500), atol=1e-6))) == (
        True,
        True,
    )
    assert np.array_equal(out[:10000], audio[:10000])
    assert np.array_equal(out[210000:], audio[210000:])


def test_long_span_blocks_without_an_estimate_keep_the_source(tmp_path):
    """A channel whose blocks find nothing keeps its samples; the other channel is still repaired."""
    audio = _write(tmp_path / "in.wav", 150.0)
    span = defect_span_apply.Span(0, 150000, (0, 1))

    def left_only(signal, start, end, rate, found_span):
        return None if seen.append(1) or len(seen) % 2 == 0 else _half(signal, start, end, rate, found_span)

    seen = []
    assert defect_span_apply.patch(tmp_path / "in.wav", tmp_path / "out.wav", [span], left_only, 0) == 1
    out = sf.read(tmp_path / "out.wav", dtype="float32", always_2d=True)[0]
    assert np.array_equal(out[:, 1], audio[:, 1])
    assert not np.array_equal(out[:, 0], audio[:, 0])


def test_overlapping_long_spans_keep_both_channel_repairs(tmp_path):
    audio = _write(tmp_path / "in.wav", 91.0)
    spans = [defect_span_apply.Span(0, 90000, (1,)), defect_span_apply.Span(1, 90001, (0,))]
    assert defect_span_apply.patch(tmp_path / "in.wav", tmp_path / "out.wav", spans, _half, 500) == 2
    expected = _reference(_reference(audio, spans[0], _half, 500), spans[1], _half, 500)
    np.testing.assert_array_equal(sf.read(tmp_path / "out.wav", dtype="float32")[0], expected)


def test_blocks_overlap_and_cover_the_span():
    """Neighbouring blocks overlap by the overlap and the last one ends at the span's end."""
    assert defect_span_apply.blocks(250, 100, 10) == [(0, 105), (95, 205), (195, 250)]
    assert defect_span_apply.blocks(202, 100, 10) == [(0, 105), (95, 202), (195, 202)]


def test_bounds_floor_the_start_and_ceil_the_end():
    """A rescaled event keeps its edge samples: 3 -> 3.3 floors to 3, 7 -> 7.7 ceils to 8."""
    found = defect_span_apply.spans({"sample_rate": 10, "events": [{"type": "hum", "start": 3, "end": 7}]}, "hum", 11, 100, 1)
    assert [(span.start, span.end) for span in found] == [(3, 8)]


def test_a_non_numeric_rate_is_no_map():
    """A map whose sample rate does not read as a number is not loaded (no exception)."""
    assert defect_span_apply.load({"defect_map": {"version": 2, "events": [], "sample_rate": "fast"}}) is None
    assert defect_span_apply.load({"defect_map": {"version": 2, "events": [], "sample_rate": [1]}}) is None
