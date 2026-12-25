"""A repair no retry can settle goes back to the original, without taking a good neighbour or making anything louder."""

import numpy as np
import pytest

from modules import verified_joins, verified_repair, verified_settle

RATE = 8000


@pytest.fixture(name="no_joins", autouse=True)
def _no_joins(monkeypatch):
    """The undo is what is left when no join of the fill settles the click."""
    monkeypatch.setattr(verified_joins, "trials", lambda _audio, _event: ())


def _new_count(before, after, events, rate, offset_db):
    return len(verified_settle._look(verified_settle._track(before, events, rate, offset_db), after).runs)


def _programme(seconds=1.0):
    time = np.arange(int(seconds * RATE)) / RATE
    mono = 0.2 * np.sin(2.0 * np.pi * 220.0 * time)
    return np.column_stack([mono, mono]).astype(np.float32)


def _stuck(kind="dropout", channels=1):
    """A clean original, a repair of 3000-3100 that left a click just past its end, and its one mapped event."""
    original = _programme(3)[:, :channels].copy()
    repaired = original.copy()
    repaired[3000:3100] *= 0.5
    repaired[3101] += 0.9
    return original, repaired, {"type": kind, "start": 3000, "end": 3100, "channel": 0}


def _clicks_past_the_dropout(monkeypatch):
    """A detector that reports a click at 3101 while the repair stands: undoing the repair removes it."""

    def detect(mono, _rate, offset, core, _channel, _offset_db):
        if not core[0] <= 3101 < core[1] or abs(mono[3050 - offset]) >= abs(_programme(3)[3050, 0]):
            return []
        return [{"start": 3101, "end": 3102, "meta": {"audible": True}}]

    monkeypatch.setattr(verified_settle.defect_impulses, "click_events", detect)


def test_a_repair_no_retry_can_settle_is_put_back_to_the_original(monkeypatch):
    _clicks_past_the_dropout(monkeypatch)
    original, repaired, event = _stuck()
    repaired[3101] = original[3101]
    far = {"type": "click", "start": 9000, "end": 9004, "channel": 0}
    repaired[9000:9004] = 0.1
    settled = verified_settle.settle(original, repaired, [event, far], RATE, 100.0, lambda *_: 1.0)
    np.testing.assert_array_equal(settled[:9000], original[:9000])
    np.testing.assert_array_equal(settled[9000:], repaired[9000:])
    assert verified_repair._still_kept(2, original, repaired, settled, [event, far]) == 1
    assert verified_repair._still_kept(2, original, repaired, original.copy(), [event, far]) == 0
    assert verified_repair._still_kept(1, original, repaired, settled, [event, far]) == 1
    assert verified_repair._still_kept(2, original, repaired, repaired, [event, far]) == 2


def test_an_undo_that_leaves_the_click_there_is_refused():
    original, repaired, event = _stuck()
    assert _new_count(original, repaired, [event], RATE, 100.0) == 1
    assert verified_settle.settle(original, repaired, [event], RATE, 100.0, lambda *_: 1.0) is repaired


def test_only_the_channel_with_the_new_click_is_put_back(monkeypatch):
    _clicks_past_the_dropout(monkeypatch)
    original, repaired, event = _stuck(channels=2)
    repaired[:, 1] = original[:, 1] * 1.5
    settled = verified_settle.settle(original, repaired, [{**event, "channel": None}], RATE, 100.0, lambda *_: 1.0)
    np.testing.assert_array_equal(settled[3000:3100, 0], original[3000:3100, 0])
    np.testing.assert_array_equal(settled[:, 1], repaired[:, 1])


def _flagged(monkeypatch, *culprits):
    """A detector that reports a click at 3101 while any of `culprits`' samples is still repaired (1.0)."""

    def detect(mono, _rate, offset, core, _channel, _offset_db):
        audible = core[0] <= 3101 < core[1] and any(mono[at - offset] == 1.0 for at in culprits)
        return [{"start": 3101, "end": 3102, "meta": {"audible": True}}] if audible else []

    monkeypatch.setattr(verified_settle.defect_impulses, "click_events", detect)


def _repairs(*spans):
    """A silent original, a copy holding 1.0 on each `(start, end)` repair, and their dropout events."""
    original = np.zeros((3 * RATE, 1), dtype=np.float32)
    repaired = original.copy()
    for start, end in spans:
        repaired[start:end] = 1.0
    return original, repaired, [{"type": "dropout", "start": start, "end": end, "channel": 0} for start, end in spans]


def test_a_good_repair_beside_the_same_click_is_not_undone_with_the_one_that_made_it(monkeypatch):
    _flagged(monkeypatch, 3050)
    original, repaired, events = _repairs((3103, 3120), (3000, 3101))
    settled = verified_settle.settle(original, repaired, events, RATE, 100.0, lambda *_: 0.0)
    assert not settled[3000:3101].any()
    np.testing.assert_array_equal(settled[3101:], repaired[3101:])


def test_repairs_that_only_together_leave_the_click_are_undone_together(monkeypatch):
    _flagged(monkeypatch, 3050, 3110)
    original, repaired, events = _repairs((3000, 3101), (3103, 3120))
    settled = verified_settle.settle(original, repaired, events, RATE, 100.0, lambda *_: 0.0)
    np.testing.assert_array_equal(settled, original)


def _half_undone(audio, event, *_):
    """Louder than the original when only part of the span holds its repair."""
    share = float(np.mean(audio[slice(event["start"], event["end"]), 0]))
    return {0.0: 10.0, 1.0: 0.0}.get(share, 30.0)


def test_an_undo_that_makes_an_overlapping_repair_audible_takes_both_back(monkeypatch):
    _flagged(monkeypatch, 3050)
    original, repaired, events = _repairs((3000, 3101), (2900, 3040))
    settled = verified_settle.settle(original, repaired, events, RATE, 100.0, _half_undone)
    np.testing.assert_array_equal(settled, original)


def test_an_undo_that_makes_a_mapped_event_louder_than_the_original_is_refused(monkeypatch):
    _flagged(monkeypatch, 3050)
    original, repaired, events = _repairs((3000, 3101))
    track = verified_settle._track(original, events, RATE, 100.0, lambda audio, *_: 0.0 if audio[3050, 0] else 10.0)
    held = verified_settle._look(track, repaired)
    assert verified_settle._undo_allowed(track, held, verified_settle._look(track, original), events)
    assert not verified_settle._undo_allowed(track, held, verified_settle._look(track, original), [])
    monkeypatch.setattr(verified_settle, "_undo_allowed", lambda *_: False)
    assert verified_settle.settle(original, repaired, events, RATE, 100.0, lambda *_: 0.0) is repaired


def test_put_back_leaves_a_neighbour_repair_and_clears_what_a_retry_wrote_past_the_span():
    original, repaired = np.zeros((100, 1), np.float32), np.zeros((100, 1), np.float32)
    repaired[40:50] = 1
    repaired[54:60] = 2
    retried = repaired.copy()
    retried[36:40] = 3
    retried[54:60] = 4
    undone, near = {"start": 40, "end": 50}, {"start": 54, "end": 60}
    out = verified_settle._put_back(original, retried, repaired, [undone], [near])
    np.testing.assert_array_equal(out[:54], 0)
    np.testing.assert_array_equal(out[54:60], 4)
