"""Round 7 of the head-switch buzz detector: `retrack` reads each field's own polarity, moves field by field, sends
back only the colliding fields, counts a peak once, and tracks a long train in linear time.
"""

import time

import numpy as np

from modules import headswitch_buzz
from modules.impulse_repair import _residual

PERIOD = 882.0


def _cpu_seconds(call, repeats):
    """(fewest CPU seconds of the calling thread over `repeats` runs, the last result): wall-clock load cannot move it."""
    best, result = float("inf"), None
    for _ in range(repeats):
        start = time.thread_time()
        result = call()
        best = min(best, time.thread_time() - start)
    return best, result


def _train(count=40, offset=500):
    """(envelope, signed envelope, glitch instants) of a clean train of glitches 10 deviations high."""
    instants = (np.arange(count) * PERIOD + offset).round().astype(np.int64)
    envelope = np.zeros(int(instants[-1] + 3000))
    envelope[instants] = 10.0
    return envelope, envelope.copy(), instants


def test_alternating_polarity_still_moves_a_field_back():
    """Fields alternate polarity, so a train-wide median sign is 0: the field 8 samples off still returns (round 5)."""
    envelope, signed, true = _train()
    signed[true[::2]] *= -1.0
    assert np.median(signed[true]) == 0.0
    located = true.copy()
    located[10] += 8
    envelope[located[10]] = signed[located[10]] = 1.0
    assert headswitch_buzz.retrack(envelope, located, PERIOD, 2, signed)[10] == true[10]


def test_polarity_changing_along_the_train_still_moves_a_field_back():
    envelope, signed, true = _train()
    signed[true[20:]] *= -1.0
    located = true.copy()
    located[30] += 8
    envelope[located[30]] = 1.0
    signed[located[30]] = 1.0
    assert headswitch_buzz.retrack(envelope, located, PERIOD, 2, signed)[30] == true[30]


def test_one_bad_move_vetoes_no_good_move_and_no_good_move_carries_it():
    """Three fields on noise return to their glitches; a real glitch off the fit, its near peak small and of the
    other polarity, stays."""
    envelope, signed, true = _train()
    located = true.copy()
    for field in (5, 15, 25):
        located[field] += 8
        envelope[located[field]], signed[located[field]] = 1.0, 0.5
    located[33] += 8
    envelope[located[33]] = signed[located[33]] = 50.0
    envelope[true[33]], signed[true[33]] = 2.0, -2.0
    out = headswitch_buzz.retrack(envelope, located, PERIOD, 2, signed)
    assert [out[field] == true[field] for field in (5, 15, 25)] == [True, True, True]
    assert out[33] == located[33]


def test_field_polarity_reads_each_parity():
    _envelope, signed, true = _train(count=20)
    signed[true[1::2]] *= -1.0
    polarity = headswitch_buzz.field_polarity(signed, true, PERIOD)
    assert polarity[::2].tolist() == [1.0] * 10
    assert polarity[1::2].tolist() == [-1.0] * 10


def test_field_polarity_is_zero_without_a_majority():
    signed = np.zeros(20000)
    instants = (np.arange(20) * PERIOD + 100).round().astype(np.int64)
    signed[instants] = np.tile([1.0, 1.0, -1.0, -1.0], 5)
    assert not headswitch_buzz.field_polarity(signed, instants, PERIOD).any()


def test_collision_sends_back_only_the_colliding_fields():
    """Field 2 loses 500 to field 1 and returns to 520, where field 3 moved: field 3 returns too, while field 0,
    field 1 and field 4 keep their moves (round 6 sent every field back)."""
    chosen = np.asarray([110, 500, 500, 520, 905])
    instants = np.asarray([100, 490, 520, 540, 900])
    centres = np.asarray([110.0, 500.0, 500.0, 520.0, 905.0])
    assert headswitch_buzz.distinct_fields(chosen, instants, centres).tolist() == [110, 500, 520, 540, 905]


def test_collision_chain_sends_back_in_turn():
    chosen = np.asarray([500, 500, 520, 540])
    instants = np.asarray([490, 520, 540, 560])
    centres = np.asarray([500.0, 505.0, 520.0, 540.0])
    assert headswitch_buzz.distinct_fields(chosen, instants, centres).tolist() == [500, 520, 540, 560]


def test_a_peak_two_fields_reach_is_counted_once():
    """Two outliers converge on one peak: only the one nearer its fit scores it, the other keeps its instant."""
    instants = np.asarray([100, 490, 530, 900])
    found = np.asarray([100, 510, 510, 900])
    centres = np.asarray([100.0, 505.0, 512.0, 900.0])
    assert headswitch_buzz._shared_peaks_back(found, instants, centres).tolist() == [100, 510, 530, 900]


def test_a_peak_another_field_holds_is_not_taken():
    instants = np.asarray([100, 490, 510, 900])
    found = np.asarray([100, 510, 510, 900])
    centres = np.asarray([100.0, 509.0, 510.0, 900.0])
    assert headswitch_buzz._shared_peaks_back(found, instants, centres).tolist() == [100, 490, 510, 900]


def test_tracked_positions_match_the_full_scan():
    """Bisected windows give the full scan's positions, bit for bit."""
    rng = np.random.default_rng(3)
    instants = np.sort((np.arange(400) * PERIOD + rng.normal(0, 4, 400)).round().astype(np.int64))
    instants = np.delete(instants, [50, 51, 200])
    fast = headswitch_buzz.tracked_positions(instants, PERIOD, 2)
    slow = np.asarray([headswitch_buzz.tracked_position(instants, instant, PERIOD, 2) for instant in instants])
    assert fast.tobytes() == slow.tobytes()


def test_envelope_and_polarity_match_their_separate_reads():
    signal = np.random.default_rng(4).normal(0, 0.1, 30000)
    envelope, polarity = headswitch_buzz.envelope_and_polarity(signal)
    assert envelope.tobytes() == headswitch_buzz.outlier_envelope(signal).tobytes()
    assert polarity.tobytes() == np.sign(_residual(signal)[0]).tobytes()


def test_retrack_runs_200k_fields_in_linear_time():
    """A one-hour span holds about 200k fields: round 6's whole-array scans took 5.8 s at 12k and grew as n^2."""
    rng = np.random.default_rng(0)
    count = 200_000
    instants = (np.arange(count) * PERIOD + 500 + rng.normal(0, 1, count)).round().astype(np.int64)
    envelope = rng.random(int(instants[-1] + 3000))
    envelope[instants] += 10.0
    signed = envelope * np.sign(rng.normal(size=len(envelope)))
    signed[instants] = envelope[instants]
    small_cpu, small = _cpu_seconds(lambda: headswitch_buzz.retrack(envelope, instants[:20_000], PERIOD, 2, signed), repeats=3)
    full_cpu, out = _cpu_seconds(lambda: headswitch_buzz.retrack(envelope, instants, PERIOD, 2, signed), repeats=1)
    assert len(small) == 20_000
    assert len(out) == count
    # 10x the fields: linear costs ~10x, quadratic ~100x. The calling thread's CPU time ignores pauses and other load.
    assert full_cpu < 30.0 * max(small_cpu, 1e-3)
