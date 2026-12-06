"""The harness's aligner: the loudest spans voting by GCC-PHAT, abstention, polarity, and the old head search kept for stored scores."""

import numpy as np
import scipy.signal

from modules.ear import pair_alignment as pa

RATE = 44100
MUX = 219


def _speechlike(seconds, seed=3, floor=1e-3):
    """Band-limited noise gated by a random 100 ms syllable pattern over a faint hiss floor."""
    rng = np.random.default_rng(seed)
    count = int(seconds * RATE)
    sos = scipy.signal.butter(4, [200.0, 4000.0], btype="band", fs=RATE, output="sos")
    voiced = scipy.signal.sosfilt(sos, rng.standard_normal(count))
    gates = np.repeat(rng.uniform(0.0, 1.0, count // 4410 + 1) > 0.4, 4410).astype(float)
    envelope = scipy.signal.lfilter([0.01], [1.0, -0.99], gates[:count])
    return 0.3 * voiced * envelope + floor * rng.standard_normal(count)


def _late(signal, lag):
    """`signal` delayed by `lag` samples, cut to its own length."""
    return np.concatenate((np.zeros(lag), signal))[: len(signal)]


def _old_align_lag(reference, estimate):
    """The aligner the harness used until 2026-10-11, copied verbatim from `score_reference._align`."""
    span = min(len(reference), len(estimate), 10 * 1024 * 8)
    correlation = scipy.signal.correlate(estimate[:span], reference[:span], mode="full")
    lag = int(np.argmax(np.abs(correlation))) - (span - 1)
    return max(-4096, min(4096, lag))


def test_a_lag_behind_a_silent_lead_in_is_found_where_the_head_search_fails():
    """6 s of hiss the restoration removed, then programme: the old search reads the empty head, the vote reads the programme."""
    source = _speechlike(20.0)
    source[: 6 * RATE] = 1e-3 * np.random.default_rng(9).standard_normal(6 * RATE)
    output = _late(source, MUX) * 0.5
    output[: 6 * RATE + MUX] = 0.0
    alignment = pa.gcc_alignment(source, output, RATE)
    assert (alignment.lag, alignment.status, alignment.polarity) == (MUX, pa.STATUS_OK, 1)
    assert alignment.vote.agree >= 4
    assert pa.legacy_alignment(source, output).lag != MUX


def test_an_inverted_output_reads_its_polarity():
    source = _speechlike(12.0)
    alignment = pa.gcc_alignment(source, -0.7 * _late(source, MUX), RATE)
    assert (alignment.lag, alignment.polarity) == (MUX, -1)
    assert alignment.vote.coherence > 0.5
    assert pa.legacy_alignment(source, -_late(source, MUX)).polarity == -1


def test_a_gain_ridden_output_like_dynamic_loudnorm_keeps_its_lag():
    """+-9 dB at 0.3 Hz on top of a 12 dB ramp: the phase alone decides the peak."""
    source = _speechlike(30.0, seed=11)
    times = np.arange(len(source)) / RATE
    gain = 10.0 ** ((9.0 * np.sin(2.0 * np.pi * 0.3 * times) + 12.0 * times / times[-1]) / 20.0)
    alignment = pa.gcc_alignment(source, _late(source * gain, MUX), RATE)
    assert (alignment.lag, alignment.status) == (MUX, pa.STATUS_OK)


def test_an_unrelated_output_makes_the_aligner_abstain():
    source = _speechlike(15.0, seed=1)
    stranger = _speechlike(15.0, seed=2)
    alignment = pa.gcc_alignment(source, stranger, RATE)
    assert (alignment.lag, alignment.applied_lag, alignment.status, alignment.reason) == (None, 0, pa.STATUS_ABSTAINED, "weak correlation")
    assert alignment.polarity is None
    assert pa.gcc_alignment(source, stranger, RATE, prior_lag=MUX).applied_lag == MUX


def test_spans_that_disagree_make_the_aligner_abstain():
    """Every 3 s carries its own lag (a warp a constant shift cannot undo): no lag wins half the spans."""
    source = _speechlike(21.0, seed=4)
    piece = 3 * RATE
    lags = np.repeat(100 + 600 * np.arange(7), piece)
    output = source[np.maximum(np.arange(7 * piece) - lags, 0)]
    alignment = pa.gcc_alignment(source, output, RATE)
    assert (alignment.status, alignment.reason, alignment.lag) == (pa.STATUS_ABSTAINED, "spans disagree", None)
    assert alignment.vote.spans == 7


def test_silence_and_a_too_short_pair_abstain_with_their_reason():
    silent = pa.gcc_alignment(np.zeros(5 * RATE), np.zeros(5 * RATE), RATE)
    short = pa.gcc_alignment(np.ones(1000), np.ones(1000), RATE)
    assert (silent.reason, silent.vote.spans) == ("no programme", 0)
    assert (short.reason, short.applied_lag) == ("too short", 0)


def test_a_pair_shorter_than_one_span_is_read_on_that_span():
    source = _speechlike(1.0, seed=6)
    alignment = pa.gcc_alignment(source, _late(source, 37), RATE)
    assert (alignment.lag, alignment.vote.spans, alignment.vote.agree) == (37, 1, 1)


def test_the_prior_breaks_a_tie_between_equal_peaks():
    """Two equal echoes at 100 and 300 samples are two equal peaks: the prior picks one, the smaller shift wins without it."""
    source = _speechlike(8.0, seed=13)
    output = 0.5 * (_late(source, 100) + _late(source, 300))
    assert pa.gcc_alignment(source, output, RATE).lag == 100
    assert pa.gcc_alignment(source, output, RATE, prior_lag=290).lag == 300


def test_narrowband_programme_keeps_its_integer_lag_with_or_without_a_prior():
    """150-1200 Hz programme over a hiss the output lost: its lobe's shoulders stand within 10 % of the peak, but never contend."""
    rng = np.random.default_rng(17)
    count = 12 * RATE
    sos = scipy.signal.butter(6, [200.0, 1200.0], btype="band", fs=RATE, output="sos")
    gates = np.repeat(rng.uniform(0.0, 1.0, count // 4410 + 1) > 0.4, 4410).astype(float)
    programme = 0.3 * scipy.signal.sosfilt(sos, rng.standard_normal(count)) * scipy.signal.lfilter([0.01], [1.0, -0.99], gates[:count])
    source = programme + 1e-2 * rng.standard_normal(count)
    output = _late(programme, MUX)
    assert [pa.gcc_alignment(source, output, RATE, prior).lag for prior in (None, MUX + 3, MUX - 3)] == [MUX, MUX, MUX]


def test_only_local_maxima_contend_in_the_tie_break():
    heights = np.array([0.2, 0.95, 1.0, 0.97, 0.1, 0.92, 0.3])
    assert pa.local_maxima(heights).tolist() == [False, False, True, False, False, True, False]
    lags = np.arange(-3, 4)
    assert pa._tie_break(lags, heights, None) == 2
    assert pa._tie_break(lags, heights, 3) == 5
    assert pa.local_maxima(np.array([1.0, 0.5, 2.0])).tolist() == [True, False, True]


def _early(signal, lead):
    """`signal` `lead` samples early, its tail held at its own length with silence."""
    return np.concatenate((signal[lead:], np.zeros(lead)))
