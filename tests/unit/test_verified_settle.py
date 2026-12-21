"""Settle leaves a repair unchanged when it added no audible click outside the mapped spans."""

import numpy as np

from modules import verified_repair, verified_settle

RATE = 8000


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
    assert verified_settle._new_count(audio, audio, [{"start": 1000, "end": 1100}], RATE, 0.0) == 1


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
