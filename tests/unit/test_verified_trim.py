"""Trim over-wide crackle spans to their dense click cluster."""

import numpy as np

from modules import verified_trim

RATE = 8000


def test_an_over_wide_crackle_span_is_trimmed_to_its_dense_cluster():
    clicks = [{"start": 1000 + 20 * index, "end": 1001 + 20 * index} for index in range(8)]
    clicks.append({"start": 1000 + 20 * 8 + 2000, "end": 1001 + 20 * 8 + 2000})
    span = verified_trim.dense_click_span(clicks)
    assert span == (clicks[0]["start"], clicks[7]["end"])


def test_a_non_crackle_event_is_left_alone():
    audio = np.zeros((RATE, 2), dtype=np.float32)
    event = {"type": "click", "start": 10, "end": 12, "channel": 0}
    assert verified_trim.trim_event(event, audio, RATE) is event
