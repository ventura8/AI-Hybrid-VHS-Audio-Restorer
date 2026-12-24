"""Settle leaves a repair unchanged when it added no audible click outside the mapped spans."""

import numpy as np

from modules import verified_hum, verified_repair, verified_settle

RATE = 8000


def _new_count(before, after, events, rate, offset_db):
    return len(verified_settle._look(verified_settle._track(before, events, rate, offset_db), after).runs)


def test_continuous_hum_does_not_hide_a_new_dropout_edge_click():
    rate = 48000
    before = np.zeros((8 * rate, 2), dtype=np.float32)
    before[4800] = 0.8
    after = before.copy()
    after[96481] = 0.8
    hum = {"type": "hum", "start": 0, "end": len(before)}
    dropout = {"type": "dropout", "start": 96000, "end": 96480}
    assert _new_count(before, after, [hum, dropout], rate, 100.0) == 1
    assert _new_count(before, before, [hum, dropout], rate, 100.0) == 0


def test_hum_repair_preserves_clean_margins_and_checks_inside_the_span():
    audio = _programme(6)
    margin = RATE // 2
    stop = len(audio) - margin
    time = np.arange(stop - margin) / RATE
    phase = 2 * np.pi * 50 * time
    audio[margin:stop] += (0.1 * np.sin(phase) + 0.05 * np.sin(3 * phase))[:, None]
    event = {"type": "hum", "start": margin, "end": stop, "channel": None, "severity": 20.0, "meta": {"mains_hz": 50.0}}
    repaired = verified_hum.repair_span(audio, event, RATE)
    assert not np.array_equal(repaired[margin:stop], audio[margin:stop])
    np.testing.assert_array_equal(repaired[:margin], audio[:margin])
    np.testing.assert_array_equal(repaired[stop:], audio[stop:])
    offset = verified_repair._offset_db(audio)
    assert _new_count(audio, repaired, [event], RATE, offset) == 0
    repaired[margin + RATE // 10] += 0.9
    assert _new_count(audio, repaired, [event], RATE, offset) == 1


def _programme(seconds=1.0):
    time = np.arange(int(seconds * RATE)) / RATE
    mono = 0.2 * np.sin(2.0 * np.pi * 220.0 * time)
    return np.column_stack([mono, mono]).astype(np.float32)


def test_settle_is_identity_when_no_new_click_appeared():
    audio = _programme()
    event = {"type": "click", "start": 2000, "end": 2005, "channel": None, "severity": 30.0, "meta": {}}
    settled = verified_settle.settle(audio, audio, [event], RATE, 0.0, verified_repair._score)
    assert np.array_equal(settled, audio)


def test_a_faded_programme_join_is_tried_before_the_unfaded_write():
    audio = _programme()
    attempt = np.array(audio, copy=True)
    span = (2000, 2400)
    attempt[slice(span[0], span[1])] *= 0.5
    joins = verified_repair._joins(audio, attempt, span, RATE)
    fade, plain = joins
    assert len(joins) == 2
    assert np.array_equal(plain[slice(span[0], span[1])], attempt[slice(span[0], span[1])])
    assert not np.array_equal(fade[slice(span[0], span[0] + 4)], plain[slice(span[0], span[0] + 4)])


def test_clip_fade_mirrors_the_correction_at_both_ends():
    audio = np.ones(10)
    verified_settle._fade_one(np.full(10, 0.6), audio, {"start": 1, "end": 9}, 4)
    np.testing.assert_allclose(audio, [1, 0.68, 0.76, 0.84, 0.92, 0.92, 0.84, 0.76, 0.68, 1])


def test_relocated_click_outside_clip_counts_as_new(monkeypatch):
    runs = iter([(990, 992), (1101, 1103)])

    def detect(*_args):
        start, stop = next(runs)
        return [{"start": start, "end": stop, "meta": {"audible": True}}]

    monkeypatch.setattr(verified_settle.defect_impulses, "click_events", detect)
    audio = _programme()
    assert _new_count(audio, audio + 0.01, [{"start": 1000, "end": 1100}], RATE, 0.0) == 1


def test_settlement_scans_bounded_blocks_with_unique_boundary_ownership(monkeypatch):
    block = RATE + 137
    audio = np.zeros((4 * block + 101, 2), dtype=np.float32)
    audio[[block - 1, 2 * block, 3 * block + 1], :] = 0.8
    mapped = verified_settle.verified_window.SpanIndex()
    expected = verified_settle._outside(audio, mapped, RATE, 100.0)
    assert len(expected) == 3
    calls = []
    detector = verified_settle.defect_impulses.click_events

    def detect(samples, rate, offset, core, channel, offset_db):
        calls.append((offset, core, len(samples)))
        return detector(samples, rate, offset, core, channel, offset_db)

    monkeypatch.setattr(verified_settle.defect_map, "_block_frames", lambda rate: block)
    monkeypatch.setattr(verified_settle.defect_impulses, "click_events", detect)
    assert verified_settle._outside(audio, mapped, RATE, 100.0) == expected
    assert calls == [
        (0, (0, block), block + RATE),
        (block - RATE, (block, 2 * block), block + 2 * RATE),
        (2 * block - RATE, (2 * block, 3 * block), block + 2 * RATE),
        (3 * block - RATE, (3 * block, 4 * block), RATE + block + 101),
        (4 * block - RATE, (4 * block, len(audio)), RATE + 101),
    ]


def test_tonal_repair_protects_new_transient_only_on_affected_channel():
    original = _programme(3)
    trial = original.copy()
    trial[12000, 0] += 0.9
    trial[16000, 1] += 0.0001
    event = {"type": "hum", "start": 2000, "end": 21000, "channel": 0}
    result = verified_settle.settle(original, trial, [event], RATE, 100.0, lambda *_: 0.0)
    np.testing.assert_array_equal(result[:, 0], original[:, 0])
    np.testing.assert_array_equal(result[:, 1], trial[:, 1])


def test_transient_protection_refuses_to_restore_audible_hum():
    original = _programme(3)
    trial = original.copy()
    trial[12000] += 0.9
    event = {"type": "hum", "start": 2000, "end": 21000}
    assert verified_settle.settle(original, trial, [event], RATE, 100.0, lambda *_: 1.0) is trial


def test_settlement_leaves_a_distant_quiet_click_alone(monkeypatch):
    original = _programme(3)
    repaired = original.copy()
    repaired[3000] += 0.9
    events = [{"type": "click", "start": end - 2, "end": end} for end in (3000, 17000)]

    def fill(window, start, stop, order):
        window[start:stop] = original[3000, 0]

    monkeypatch.setattr(verified_settle.event_repair, "interpolate", fill)
    settled = verified_settle.settle(original, repaired, events, RATE, 100.0, lambda *_: 0.0)
    np.testing.assert_array_equal(settled, original)


def test_settlement_rejects_unmasking_a_quiet_mapped_event():
    original = _programme()
    repaired = original.copy()
    repaired[3000] += 0.9
    trial = original.copy()
    trial[5010] += 0.9
    events = [{"type": "click", "start": 5010, "end": 5015}]

    def excess(audio, event, rate, offset):
        return float(audio[event["start"], 0] > 0.5)

    track = verified_settle._track(original, events, RATE, 100.0, excess)
    held = verified_settle._look(track, repaired)
    assert len(verified_settle._look(track, trial).runs) < len(held.runs)
    for allowed in (verified_settle._all_silent, verified_settle._none_louder):
        assert verified_settle._accepted(track, held, trial, allowed) is None


def test_opposite_edge_clicks_are_settled_independently():
    original = np.zeros((48000, 2), dtype=np.float32)
    trial = original.copy()
    trial[24000] = (0.9, -0.9)
    event = {"type": "hum", "start": 2000, "end": 44000, "channel": None}
    result = verified_settle.settle(original, trial, [event], 48000, 100.0, lambda *_: 0.0)
    np.testing.assert_array_equal(result, original)


def test_an_event_no_repair_can_silence_does_not_veto_a_retry(monkeypatch):
    original = _programme(3)[:, :1].copy()
    repaired = original.copy()
    repaired[3000] += 0.9
    events = [{"type": "click", "start": start, "end": start + 2, "channel": 0} for start in (2998, 17000)]

    def fill(window, start, stop, _order):
        window[start:stop] = original[3000, 0]

    monkeypatch.setattr(verified_settle.event_repair, "interpolate", fill)
    stubborn = verified_settle.settle(original, repaired, events, RATE, 100.0, lambda _a, event, *_: float(event["start"] == 17000))
    np.testing.assert_array_equal(stubborn, original)


def test_a_retry_rescans_only_the_blocks_it_changed_and_reads_the_same_clicks(monkeypatch):
    block = RATE + 137
    monkeypatch.setattr(verified_settle.defect_map, "_block_frames", lambda rate: block)
    original = _programme(12)[:, :1].copy()
    trial = original.copy()
    trial[[2 * block + 5000, 7 * block + 10]] += 0.8
    track = verified_settle._track(original, [], RATE, 100.0)
    scanned = []
    detector = verified_settle.defect_impulses.click_events

    def detect(samples, rate, offset, core, channel, offset_db):
        scanned.append(core[0] // block)
        return detector(samples, rate, offset, core, channel, offset_db)

    monkeypatch.setattr(verified_settle.defect_impulses, "click_events", detect)
    held = verified_settle._look(track, trial)
    assert scanned == [1, 2, 3, 6, 7]
    assert held.blocks == verified_settle._outside_blocks(trial, track.mapped, RATE, 100.0)
    scanned.clear()
    again = verified_settle._look(track, trial.copy(), held)
    assert not scanned
    assert (again.blocks, again.runs) == (held.blocks, held.runs)
