"""Gap-repair review fixes (`two_pass_defect_repair`, `two_pass_gap_similarity`): sample-exact dropout edges, merged
neighbouring gaps, the pending-damage mask, the copy beside a crackle span, and the damage index's cost."""

from unittest.mock import patch

import numpy as np

from modules import config as cfg
from modules import defect_levels, event_plan, event_repair

RATE = 44100


def _music(seconds=6.0, seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(int(RATE * seconds)) / RATE
    notes = np.asarray((220.0, 277.0, 330.0, 440.0))[(t // 0.25).astype(int) % 4]
    phase = 2.0 * np.pi * np.cumsum(notes) / RATE
    decay = np.exp(-3.0 * (t % 0.25))
    return (0.3 * (np.sin(phase) + np.sin(2 * phase) / 2 + np.sin(3 * phase) / 3) * decay + 0.003 * rng.standard_normal(len(t))).astype(
        np.float64
    )


def _event(start, stop, kind="dropout", channel=None, severity=40.0):
    return {"type": kind, "start": int(start), "end": int(stop), "channel": channel, "severity": severity, "meta": {}}


def _map(*events):
    return {"version": 2, "sample_rate": RATE, "source_sha": "0" * 64, "events": list(events)}


def _snr(out, clean, span):
    part = slice(*span)
    error = out[part] - clean[part]
    return 10.0 * np.log10(np.sum(clean[part] ** 2) / max(np.sum(error**2), 1e-20))


def test_dropout_edges_are_sample_exact():
    signal = _music()
    truth = []
    for first, length in ((int(1.3 * RATE) + 23, 889), (int(2.9 * RATE) + 23, 1771), (int(4.5 * RATE) + 5, 2653)):
        signal[slice(first, first + length)] = 1e-5 * np.random.default_rng(first).standard_normal(length)
        truth.append((first, first + length))
    found = [(event["start"], event["end"]) for event in defect_levels.dropout_events(signal, RATE, 0, (0, len(signal)))]
    assert found == truth


def test_a_held_value_extends_the_hole():
    signal = _music()
    first, stop = int(2.0 * RATE) + 17, int(2.0 * RATE) + 17 + 1500
    signal[first:stop] = 0.0
    found = defect_levels.dropout_events(signal, RATE, 0, (0, len(signal)))
    assert [(event["start"], event["end"]) for event in found] == [(first, stop)]


def test_gaps_within_the_merge_reach_on_one_channel_are_one():
    gaps = [(_event(0, 400), 0, 400), (_event(400, 800), 400, 800), (_event(5000, 5010, "click", 0), 5000, 5010)]
    gaps.append((_event(5050, 5060, "click", 1), 5050, 5060))
    gaps += [(_event(6000, 6003, "click", 0), 6000, 6003), (_event(6020, 6023, "click", 0), 6020, 6023)]
    gaps += [(_event(7000, 7003, "click", 0), 7000, 7003), (_event(7003, 7006, "click", 0), 7003, 7006)]
    gaps.append((_event(7050, 7090, "dropout", 0), 7050, 7090))
    merged = event_plan.merged_gaps(gaps, RATE, event_repair.severity_of, 2)
    spans = [(start, stop) for _, start, stop in merged]
    assert spans == [(0, 800), (5000, 5010), (5050, 5060), (6000, 6003), (6020, 6023), (7000, 7090)]


def test_adjacent_dropouts_repair_as_one():
    clean = _music()
    first = int(3.0 * RATE)
    bad = clean.copy()
    bad[slice(first, first + 800)] = 0.0
    split, _ = event_repair.repair_array(bad[:, None], RATE, _map(_event(first, first + 400), _event(first + 400, first + 800)))
    whole, _ = event_repair.repair_array(bad[:, None], RATE, _map(_event(first, first + 800)))
    np.testing.assert_array_equal(split, whole)


def test_gaps_are_planned_before_crackle_and_ranked():
    events = [(_event(0, 9000, "crackle", 0, 4.0), 0, 9000), (_event(500, 510, "click", 0), 500, 510), (_event(10, 20), 10, 20)]
    items, damage = event_plan.plan(events, RATE, event_repair.severity_of, 1)
    assert [item[0]["type"] for item in items] == ["dropout", "click", "crackle"]
    assert [span[:2] for span in damage.spans] == [(10, 20), (500, 510)]


def test_pending_marks_only_later_damage_on_the_channel():
    items, damage = event_plan.plan(
        [(_event(100, 110), 100, 110), (_event(200, 210, "click", 0), 200, 210), (_event(300, 310, "click", 1), 300, 310)],
        RATE,
        event_repair.severity_of,
        2,
    )
    near = event_plan.Near(damage, items[0][3], 50)
    mask = near.pending((0, 400), 0)
    assert np.flatnonzero(mask).tolist() == list(range(150, 160))
    assert np.flatnonzero(near.pending((0, 400), 1)).tolist() == list(range(250, 260))
    assert event_plan.Near(damage, items[2][3]).pending((0, 400), 1) is None


def test_band_solve_never_reads_the_excluded_samples():
    window = _music(1.0)
    exclude = np.zeros(len(window), dtype=bool)
    exclude[20030:20040] = True
    coefficients = event_repair.burg(window[:10000], 64)
    results = []
    for junk in (0.0, 5.0):
        trial = window.copy()
        trial[20030:20040] = junk
        assert event_repair.band_solve(trial, (20000, 20020), coefficients, exclude)
        results.append(trial[20000:20020])
    np.testing.assert_allclose(results[0], results[1], atol=1e-9)
    assert not event_repair.band_solve(window.copy(), (10, 20), coefficients, exclude)


def test_a_gap_fit_skips_a_pending_neighbour():
    clean = _music()
    first = int(3.0 * RATE)
    bad = clean.copy()
    bad[slice(first, first + 900)] = 0.0
    bad[slice(first + 1300, first + 1340)] = 0.0
    events = _map(_event(first, first + 900), _event(first + 1300, first + 1340))
    out, _ = event_repair.repair_array(bad[:, None], RATE, events)
    alone = clean.copy()
    alone[slice(first, first + 900)] = 0.0
    lone, _ = event_repair.repair_array(alone[:, None], RATE, _map(_event(first, first + 900)))
    span = (first, first + 900)
    assert _snr(out[:, 0], clean, span) >= _snr(lone[:, 0], clean, span) - 1.0


def test_burg_masked_matches_burg_segments():
    samples = np.random.default_rng(2).standard_normal(3000)
    reliable = np.ones(3000, dtype=bool)
    reliable[500:520] = False
    runs = [samples[0:500], samples[520:3000]]
    np.testing.assert_allclose(event_repair.burg_masked(samples, reliable, 48), event_repair.burg_segments(runs, 48), atol=1e-12)


def test_the_copy_runs_beside_a_crackle_span_on_another_channel(monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_GAP_SIMILARITY", True)
    clean = _music(12.0)
    first, length = int(6.06 * RATE), int(0.15 * RATE)
    bad = clean.copy()
    bad[slice(first, first + length)] = 0.0
    gap = _event(first, first + length, channel=0)
    for crackle_channel in (1, 0):
        crackle = _event(first - 5 * RATE, first + 5 * RATE, "crackle", crackle_channel, 2.0)
        out, _ = event_repair.repair_array(np.stack([bad, clean], axis=1), RATE, _map(crackle, gap))
        assert _snr(out[:, 0], clean, (first, first + length)) > 15.0


def test_copy_spans_follow_the_channels_read():
    items, damage = event_plan.plan(
        [(_event(1000, 1100), 1000, 1100), (_event(200, 210, "click", 1), 200, 210), (_event(300, 310, "clip", 0), 300, 310)],
        RATE,
        event_repair.severity_of,
        2,
    )
    own = [item for item in items if item[1] == 1000][0][3]
    near = event_plan.Near(damage, own, 100)
    assert near.copy_spans((0, 2000), {0}) == [(200, 210)]
    assert near.copy_spans((0, 2000), None) == [(100, 110), (200, 210)]


def test_the_copy_off_never_reads_the_damage(monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_GAP_SIMILARITY", False)
    with patch.object(event_plan.Near, "copy_spans", side_effect=AssertionError):
        event_repair.repair_array(_music(2.0)[:, None], RATE, _map(_event(RATE, RATE + 8000)))


class _CountedSpans(list):
    """A span list that counts the spans read from it."""

    read = 0

    def __getitem__(self, key):
        found = super().__getitem__(key)
        self.read += len(found) if isinstance(key, slice) else 1
        return found

    def __iter__(self):
        self.read += len(self)
        return super().__iter__()


def _work_per_event(seconds):
    """`(spans read, open gaps compared)` per event over `seconds` of tape with 130 clicks a second."""
    count = 130 * seconds
    starts = np.sort(np.random.default_rng(0).choice(seconds * RATE, count, replace=False))
    events = [(_event(start, start + 3, "click", 0), int(start), int(start) + 3) for start in starts]
    with patch.object(event_plan, "_split", wraps=event_plan._split) as split:
        items, damage = event_plan.plan(events, RATE, event_repair.severity_of, 1)
    damage.spans = _CountedSpans(damage.spans)
    for _, start, stop, rank in items:
        event_plan.Near(damage, rank).pending((max(0, start - 4096), stop + 4096), 0)
    return damage.spans.read / count, sum(len(call.args[0]) for call in split.call_args_list) / count


def test_the_damage_index_scales_near_linearly():
    """The work an event takes follows the damage near it, not the tape's length. Counted, not timed: a loaded machine
    read 5.1 times the seconds for twice the events."""
    with patch.object(event_plan, "Damage", wraps=event_plan.Damage) as built:
        event_plan.plan([(_event(0, 3, "click", 0), 0, 3)], RATE, event_repair.severity_of, 1)
    assert built.call_count == 1
    small, large = _work_per_event(15), _work_per_event(60)
    assert 0 < large[0] < 1.2 * small[0]
    assert 0 < large[1] < 1.2 * small[1]


def test_a_lone_event_repairs_as_before():
    clean = _music(2.0)
    bad = clean.copy()
    bad[slice(RATE, RATE + 900)] = 0.0
    out, _ = event_repair.repair_array(bad[:, None], RATE, _map(_event(RATE, RATE + 900)))
    window = bad.astype(np.float32).astype(np.float64)
    low = RATE - event_repair.CONTEXT_MIN_SAMPLES
    part = window[slice(low, RATE + 900 + event_repair.CONTEXT_MIN_SAMPLES)].copy()
    assert event_repair.fill_gap(part, RATE - low, RATE + 900 - low, event_repair.severity_of(_event(0, 1)), RATE)
    np.testing.assert_array_equal(out[slice(RATE, RATE + 900), 0], part[slice(RATE - low, RATE + 900 - low)].astype(np.float32))
