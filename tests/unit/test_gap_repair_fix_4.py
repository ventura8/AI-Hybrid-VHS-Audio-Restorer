"""The fourth gap-repair review: a band solve with an unknown in the file's first `order` samples is refused, every
fill is held to its context's level, and the parts of an all-channel gap split by one channel's own gap fill their
common span alike on every channel (the same AR seed, the same similarity pick)."""

import logging

import numpy as np
import pytest
import scipy.signal

from modules import event_plan, event_repair, gap_similarity, gap_solve
from modules.event_repair import lsar

RATE = 44100
ORDER = 16
GAP = slice(100000, 104410)
DROPOUT = {"type": "dropout", "channel": None, "start": 100000, "end": 104410, "severity": 0.9}
CLICK = {"type": "click", "channel": 0, "start": 104410, "end": 104420, "severity": 0.5}


def _ar(rng, count):
    return scipy.signal.lfilter([1.0], [1.0, -1.6, 0.8], rng.standard_normal(count))


def _map(events):
    return {"version": 2, "sample_rate": RATE, "events": events}


@pytest.mark.parametrize("seed", range(5))
def test_clicks_at_the_head_of_the_file_stay_at_the_programme_level(seed):
    rng = np.random.default_rng(seed)
    clean = _ar(rng, 50000)
    clean = (0.1 * clean / clean.std()).astype(np.float32)[:, None]
    damaged = clean.copy()
    damaged[2:12] += 0.8
    damaged[30:33] -= 0.8
    events = [{"type": "click", "channel": None, "start": start, "end": stop, "severity": 0.6} for start, stop in ((2, 12), (30, 33))]
    repaired, count = event_repair.repair_array(damaged, RATE, _map(events))
    assert count == 2
    assert np.abs(repaired[:40, 0]).max() <= 2.0 * np.abs(clean[:40, 0]).max()


def test_a_band_with_an_unknown_before_the_order_is_refused():
    samples = _ar(np.random.default_rng(1), 4000)
    exclude = np.zeros(len(samples), dtype=bool)
    exclude[2] = True
    window = samples.copy()
    assert not gap_solve.band_solve(window, (ORDER + 2, ORDER + 6), gap_solve.burg(samples, ORDER), exclude)
    np.testing.assert_array_equal(window, samples)


@pytest.mark.parametrize("length", [10, 40])
def test_a_head_gap_with_damage_nearby_reads_as_plain_lsar(length):
    rng = np.random.default_rng(5)
    for _ in range(5):
        samples = _ar(rng, 3000)
        exclude = np.zeros(len(samples), dtype=bool)
        exclude[[length + 3, length + 4]] = True
        window, plain = samples.copy(), samples.copy()
        window[:length] = plain[:length] = 0.0
        coefficients = gap_solve.burg(samples, ORDER)
        assert gap_solve.solve(window, (0, length), coefficients, exclude, lsar) == lsar(plain, 0, length, coefficients)
        np.testing.assert_array_equal(window, plain)


def test_a_fill_far_over_its_context_is_undone_and_logged(caplog):
    samples = _ar(np.random.default_rng(2), 4000)
    window = samples.copy()

    def blown(target, start, stop, coefficients):
        target[start:stop] = 100.0
        return True

    with caplog.at_level(logging.DEBUG, logger=gap_solve.__name__):
        assert not gap_solve.solve(window, (2000, 2040), gap_solve.burg(samples, ORDER), None, blown)
    np.testing.assert_array_equal(window, samples)
    assert "rejected" in caplog.text


def test_a_blown_band_solve_falls_back_to_the_plain_solve(monkeypatch):
    samples = _ar(np.random.default_rng(3), 4000)
    exclude = np.zeros(len(samples), dtype=bool)
    exclude[2045] = True

    def blown(window, span, coefficients, damaged):
        window[slice(*span)] = 100.0
        return True

    monkeypatch.setattr(gap_solve, "band_solve", blown)
    window = samples.copy()
    assert gap_solve.solve(window, (2000, 2040), gap_solve.burg(samples, ORDER), exclude, lsar)
    assert gap_solve.fill_bounded(window, (2000, 2040), exclude)


def test_a_silent_context_bounds_the_fill_at_silence():
    window = np.zeros(400)
    assert gap_solve.fill_bounded(window, (100, 110), np.zeros(400, dtype=bool))
    window[100:110] = 1.0
    assert not gap_solve.fill_bounded(window, (100, 110), None)
    assert not gap_solve.fill_bounded(np.ones(10), (0, 10), None)


def test_burg_janssen_refuses_a_rejected_first_solve(monkeypatch):
    samples = _ar(np.random.default_rng(4), 8000)
    monkeypatch.setattr(gap_solve, "solve", lambda *args: False)
    window = samples.copy()
    assert not event_repair.burg_janssen(window, 4000, 4100, 0.5)
    np.testing.assert_array_equal(window, samples)


def test_band_unknowns_grow_through_a_chain_of_damage():
    exclude = np.zeros(400, dtype=bool)
    exclude[[80, 60, 40, 230, 250]] = True
    unknown = gap_solve.band_unknowns(exclude, (100, 220), ORDER + 4)
    assert unknown.tolist() == [40, 60, 80, *range(100, 220), 230, 250]


def _stereo(seed, repeat=False):
    rng = np.random.default_rng(seed)
    common = _ar(rng, 300000)
    if repeat:
        common = np.tile(common[:30000], 10) + 0.3 * _ar(rng, 300000)
    level = 0.4 if repeat else 0.3
    return np.stack([common + level * _ar(rng, 300000), 0.5 * common + level * _ar(rng, 300000)], 1).astype(np.float32)


def _correlation(repaired):
    return np.corrcoef(repaired[GAP, 0], repaired[GAP, 1])[0, 1]


@pytest.mark.parametrize("seed", range(4))
def test_a_split_gap_keeps_the_stereo_image_of_the_dropout_alone(seed):
    audio = _stereo(seed)
    split, _ = event_repair.repair_array(audio, RATE, _map([DROPOUT, CLICK]))
    alone, _ = event_repair.repair_array(audio, RATE, _map([DROPOUT]))
    assert abs(_correlation(split) - _correlation(alone)) <= 0.05


@pytest.mark.parametrize("seed", range(3))
def test_a_split_gap_copies_the_same_stretch_on_every_channel(seed, monkeypatch):
    monkeypatch.setattr(event_repair.cfg, "TWO_PASS_GAP_SIMILARITY", True)
    picks, original = [], gap_similarity.best_start

    def spy(*args, **kwargs):
        picks.append(original(*args, **kwargs))
        return picks[-1]

    monkeypatch.setattr(gap_similarity, "best_start", spy)
    audio = _stereo(seed, repeat=True)
    split, _ = event_repair.repair_array(audio, RATE, _map([DROPOUT, CLICK]))
    split_picks = picks[:]
    picks.clear()
    alone, _ = event_repair.repair_array(audio, RATE, _map([DROPOUT]))
    assert len(set(split_picks[:2])) == 1
    assert abs(_correlation(split) - _correlation(alone)) <= 0.05


def test_a_split_gap_with_no_pick_takes_ar_on_every_channel(monkeypatch):
    monkeypatch.setattr(event_repair.cfg, "TWO_PASS_GAP_SIMILARITY", True)
    searches = []

    def no_shared_match(_audio, start, stop, _rate, exclude=None):
        searches.append((start, stop))
        return None if exclude is not None else 20000

    monkeypatch.setattr(gap_similarity, "best_start", no_shared_match)
    copies, original = [], gap_similarity.copy_from

    def spy(*args):
        copies.append(original(*args))
        return copies[-1]

    monkeypatch.setattr(gap_similarity, "copy_from", spy)
    audio = _stereo(1)
    split, _ = event_repair.repair_array(audio, RATE, _map([DROPOUT, CLICK]))
    assert searches == [(GAP.start, CLICK["end"])]
    alone, _ = event_repair.repair_array(audio, RATE, _map([DROPOUT]))
    assert copies
    assert not any(copies)
    assert abs(_correlation(split) - _correlation(alone)) <= 0.05


def test_leading_gap_synthesis_ignores_pending_damage():
    samples = np.random.default_rng(42).normal(0, 0.01, 4096)
    samples[:200] = 0.0
    exclude = np.zeros(len(samples), dtype=bool)
    exclude[400] = True
    damaged = samples.copy()
    damaged[400] = 1.0
    for window in (samples, damaged):
        assert event_repair.fill_gap(window, 0, 200, 0.0, RATE, exclude=exclude)
    np.testing.assert_array_equal(samples[:200], damaged[:200])


# At the tail a short gap can still take the band solve. Exercise synthesis on both edges.
@pytest.mark.parametrize(("start", "length", "click"), [(0, 200, 200), (5000, gap_solve.BAND_SOLVE_MAX + 1, 4990)])
def test_edge_dropout_next_to_a_channel_click_repairs_both_channels(start, length, click):
    audio = np.random.default_rng(42).normal(0, 0.01, (5000 + length, 2)).astype(np.float32)
    gap = slice(start, start + length)
    extension = slice(click, click + 10)
    events = [{**DROPOUT, "start": start, "end": gap.stop}, {**CLICK, "start": click, "end": extension.stop}]
    audio[gap] = 0.0
    audio[extension, 0] = 1.0
    repaired, _ = event_repair.repair_array(audio, RATE, _map(events))
    audio[extension, 0] = -1.0
    other, _ = event_repair.repair_array(audio, RATE, _map(events))
    assert np.all(np.std(repaired[gap], axis=0) > 0.001)
    assert np.max(np.abs(repaired[extension, 0])) < 0.1
    np.testing.assert_array_equal(repaired[gap], other[gap])
    np.testing.assert_array_equal(repaired[extension, 1], audio[extension, 1])


@pytest.mark.parametrize("leading", [True, False])
def test_short_history_fits_both_channels_beside_a_pending_click(leading):
    rate = 48000
    gap = slice(0, 4800) if leading else slice(480, 5280)
    click = slice(4800, 4810) if leading else slice(470, 480)
    audio = np.random.default_rng(42).normal(0, 0.01, (5280, 2)).astype(np.float32)
    audio[gap] = 0.0
    audio[click, 0] = 1.0
    dropout = {**DROPOUT, "start": gap.start, "end": gap.stop, "severity": 80.0}
    events = [dropout, {**CLICK, "start": click.start, "end": click.stop}]
    repaired, _ = event_repair.repair_array(audio, rate, {**_map(events), "sample_rate": rate})
    assert np.all(np.std(repaired[gap], axis=0) > 0.001)
    np.testing.assert_array_equal(repaired[click, 1], audio[click, 1])


def test_split_parts_carry_the_common_and_outer_spans():
    gaps = [({"type": "dropout", "channel": None}, 100, 200), ({"type": "dropout", "channel": 0}, 150, 300)]
    merged = event_plan.merged_gaps(gaps, 48000, lambda event: 0, 2)
    assert [(item[0]["common"], item[0]["outer"]) for item in merged] == [((100, 200), (100, 300))] * 2
    mono = event_plan.merged_gaps(gaps, 48000, lambda event: 0, 1)
    assert "common" not in mono[0][0]


def test_a_stereo_map_keeps_the_clean_channel_with_only_channel_zero_named():
    gaps = [({"type": "dropout", "channel": None}, 100, 200), ({"type": "dropout", "channel": 0}, 150, 300)]
    merged = event_plan.merged_gaps(gaps, 48000, lambda event: 0, 2)
    assert [(item[0]["channel"], item[1], item[2]) for item in merged] == [(0, 100, 300), (1, 100, 200)]


def test_a_part_near_marks_its_extensions_pending_and_its_outer_span_off_limits():
    damage = event_plan.Damage([])
    near = event_plan.Near(damage, 0, 100, ([(300, 310)], (150, 310)))
    assert np.flatnonzero(near.pending((0, 400), 0)).tolist() == list(range(200, 210))
    assert near.copy_spans((0, 400), None) == [(50, 210)]
