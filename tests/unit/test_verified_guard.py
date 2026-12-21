"""Guards on one verified-repair attempt: identity outside the span, surroundings, holes and the fade."""

import numpy as np

from modules import verified_guard

RATE = 8000
SPAN = (2000, 2400)
START, STOP = SPAN


def _tone(seconds=1.0, hz=220.0, amp=0.2):
    time = np.arange(int(seconds * RATE)) / RATE
    mono = amp * np.sin(2.0 * np.pi * hz * time)
    return np.column_stack([mono, mono]).astype(np.float32)


def test_outside_the_span_and_fade_must_stay_bit_identical():
    before = _tone()
    after = before.copy()
    after[START:STOP] *= 0.5
    assert verified_guard.outside_identical(before, after, SPAN, RATE)
    after[10] = 0.0
    assert not verified_guard.outside_identical(before, after, SPAN, RATE)
    assert not verified_guard.accepted(before, after, SPAN, RATE)


def test_a_surroundings_octave_move_over_half_a_db_is_refused():
    before = _tone()
    after = before.copy()
    fade = verified_guard.fade_samples(RATE)
    left = slice(SPAN[0] - fade - 400, SPAN[0] - fade)
    after[left] *= 2.0
    assert not verified_guard.surroundings_ok(before, after, SPAN, RATE)


def test_a_hole_more_than_3_db_under_the_programme_is_refused():
    before = _tone()
    after = before.copy()
    after[START:STOP] = 0.0
    assert not verified_guard.hole_ok(before, after, SPAN, RATE)
    assert not verified_guard.accepted(before, after, SPAN, RATE)


def test_an_original_hole_must_be_filled_to_within_3_db():
    before = _tone()
    before[START:STOP] = 0.0
    still = before.copy()
    filled = before.copy()
    filled[START:STOP] = _tone()[START:STOP]
    assert not verified_guard.hole_ok(before, still, SPAN, RATE)
    assert verified_guard.hole_ok(before, filled, SPAN, RATE)


def test_the_fade_stays_inside_the_span_and_leaves_the_rest_identical():
    before = _tone()
    after = before.copy()
    after[START:STOP] *= 0.25
    faded = verified_guard.apply_fade(before, after, SPAN, RATE)
    assert np.array_equal(faded[:START], before[:START])
    assert np.array_equal(faded[STOP:], before[STOP:])
    assert not np.array_equal(faded[START:STOP], after[START:STOP])
    assert verified_guard.outside_identical(before, faded, SPAN, RATE)


def test_a_shape_mismatch_is_refused():
    before = _tone()
    assert not verified_guard.accepted(before, before[:100], SPAN, RATE)


def test_the_ear_refuses_a_repair_that_does_not_clear_an_audible_defect():
    assert verified_guard.clears_audible(1.5, 0.0)
    assert not verified_guard.clears_audible(1.5, 0.2)
    assert not verified_guard.clears_audible(0.0, 0.0)
    assert not verified_guard.clears_audible(-0.1, 0.0)
