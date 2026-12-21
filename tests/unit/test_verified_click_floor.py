"""The false-click floor follows the programme's level, so a quiet tape's audible clicks are repaired."""

import numpy as np

from modules import verified_consistency

RATE = 44100


def _tone(level):
    time = np.arange(RATE) / RATE
    return (level * np.sin(2 * np.pi * 220 * time)).reshape(-1, 1).astype(np.float32)


def test_a_click_on_a_quiet_programme_may_be_repaired():
    clean = _tone(0.01)
    event = {"type": "click", "start": 20000, "end": 20004, "channel": 0}
    clicked = clean.copy()
    clicked[20000:20004] += 0.012
    assert verified_consistency._ar_mismatch(clicked, event, RATE) < verified_consistency.CLICK_AR_FLOOR
    assert verified_consistency.repair_ok(clicked, clean, event, RATE)


def test_a_false_click_on_a_loud_or_quiet_programme_is_refused():
    event = {"type": "click", "start": 20000, "end": 20004, "channel": 0}
    for level in (0.01, 0.3):
        clean = _tone(level)
        assert not verified_consistency.repair_ok(clean, clean, event, RATE)
