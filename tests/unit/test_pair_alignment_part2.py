"""Second half of the tests of ``test_pair_alignment`` (split to keep each file's maintainability index at or above 20)."""

import numpy as np
import pytest

from modules.ear import pair_alignment as pa
from tests.unit.test_pair_alignment import MUX, RATE, _early, _late, _old_align_lag, _speechlike


def test_the_vote_breaks_a_tie_between_equally_supported_lags():
    peaks = [pa.SpanPeak(10, 0.5), pa.SpanPeak(11, 0.5), pa.SpanPeak(500, 0.5), pa.SpanPeak(501, 0.5)]
    assert [peak.lag for peak in pa.agreeing_peaks(peaks, None)] == [10, 11]
    assert [peak.lag for peak in pa.agreeing_peaks(peaks, 480)] == [500, 501]


def test_the_head_search_is_the_stored_one_to_the_sample():
    rng = np.random.default_rng(5)
    source = _speechlike(4.0, seed=8)
    cases = [(source, _late(source, 219)), (source, rng.standard_normal(len(source))), (np.zeros(5000), np.zeros(5000))]
    for reference, output in cases:
        assert pa.legacy_alignment(reference, output).lag == _old_align_lag(reference, output)
    assert pa.legacy_alignment(np.zeros(5000), np.zeros(5000)).lag == -4096


def test_the_method_comes_from_the_argument_then_the_environment(monkeypatch):
    monkeypatch.delenv(pa.METHOD_ENV, raising=False)
    assert pa.resolve_method() == pa.ALIGN_GCC == pa.DEFAULT_METHOD
    monkeypatch.setenv(pa.METHOD_ENV, pa.ALIGN_LEGACY)
    assert pa.resolve_method() == pa.ALIGN_LEGACY
    assert pa.resolve_method(pa.ALIGN_GCC) == pa.ALIGN_GCC
    with pytest.raises(ValueError, match="unknown alignment method"):
        pa.resolve_method("argmax")


def test_align_trims_both_sides_and_names_its_method(monkeypatch):
    monkeypatch.delenv(pa.METHOD_ENV, raising=False)
    source = _speechlike(5.0, seed=12)
    output = _late(source, MUX)
    reference, trimmed, alignment = pa.align(source, output, RATE)
    assert alignment.method == pa.ALIGN_GCC
    assert len(reference) == len(trimmed) == len(source) - MUX
    np.testing.assert_allclose(trimmed, reference)
    _ref, _out, legacy = pa.align(source, output, RATE, pa.ALIGN_LEGACY)
    assert (legacy.method, legacy.status, legacy.lag) == (pa.ALIGN_LEGACY, pa.STATUS_LEGACY, MUX)


@pytest.mark.parametrize("lag", [-pa.MAX_LAG, -21, 0, 1, 7, MUX, 1000, pa.MAX_LAG])
def test_the_same_output_at_any_lag_scores_the_same_frames(lag):
    source = _speechlike(5.0, seed=13)
    output = _late(source, lag) if lag >= 0 else _early(source, -lag)
    on_time = pa.guarded(source, source, 0)
    alignment = pa.read_alignment(source, output, RATE)
    shifted = pa.guarded(source, output, alignment.applied_lag)
    lost = max(0, -lag)
    assert alignment.applied_lag == lag
    assert len(shifted[0]) == len(shifted[1]) == len(source) - pa.MAX_LAG
    np.testing.assert_array_equal(shifted[0], on_time[0])
    np.testing.assert_array_equal(shifted[1][lost:], on_time[1][lost:])
    assert not shifted[1][:lost].any()


def test_a_short_pair_or_a_lag_past_the_bound_is_refused():
    assert pa.guarded(np.arange(100), np.arange(100), 0) is None
    long = np.arange(3 * pa.MAX_LAG)
    assert pa.guarded(long, long, pa.MAX_LAG + 1) is None


def test_an_early_stereo_output_keeps_its_channels():
    source = np.stack([np.arange(3 * pa.MAX_LAG, dtype=float)] * 2, axis=1)
    reference, output = pa.guarded(source, source[21:], -21)
    end = 2 * pa.MAX_LAG - 21
    assert output.shape == reference.shape == (end, 2)
    assert not output[:21].any()
    np.testing.assert_array_equal(output[21:], source[21:end])


def test_trim_drops_the_head_of_whichever_side_is_late():
    reference, output = pa.trim(np.arange(10), np.arange(8), -3)
    assert reference.tolist() == [3, 4, 5, 6, 7, 8, 9]
    assert output.tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert pa.trim(np.arange(4), np.arange(4), 0)[1].tolist() == [0, 1, 2, 3]


def test_the_record_a_document_carries():
    record = pa.Alignment(pa.ALIGN_GCC, 219, 219, 1, pa.STATUS_OK, "", pa.Vote(7, 6, 0.9)).as_dict()
    assert record == {
        "method": pa.ALIGN_GCC,
        "lag_samples": 219,
        "applied_lag_samples": 219,
        "polarity": 1,
        "status": pa.STATUS_OK,
        "reason": "",
        "spans": 7,
        "agree": 6,
        "coherence": 0.9,
    }


def test_span_starts_take_the_loudest_spans_apart_and_skip_silence():
    signal = np.zeros(100)
    signal[60:70] = 3.0
    signal[10:20] = 2.0
    signal[30:40] = 1.0
    assert pa.span_starts(signal, 10, count=2) == [10, 60]
    assert pa.span_starts(signal, 10) == [10, 30, 60]
    assert pa.span_starts(signal, 200) == []
    assert pa.span_starts(np.zeros(100), 10) == []


def test_a_span_without_live_bins_reads_nothing():
    assert pa.span_peak(np.zeros(4096), np.zeros(4096), RATE) is None
    assert pa.span_length(48000) == 72000
    assert pa.MUX_DELAY_S * RATE == pytest.approx(MUX)
