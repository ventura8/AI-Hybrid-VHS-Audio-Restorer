"""Regression tests for new audible clicks in the verified repair score."""

from unittest.mock import patch

import numpy as np
import pytest

from scripts import measure_verified_score as score


@pytest.mark.parametrize(
    ("after", "expected"),
    [
        ([(900, 904)], 1),
        ([(100, 101), (102, 104)], 1),
        ([(103, 107)], 0),
        ([(104, 108)], 1),
        ([], 0),
    ],
)
def test_new_clicks_match_each_original_span_once(after, expected):
    """A removed click cannot cancel a new one, even when totals agree."""
    audio = np.zeros((4800, 2))
    detections = [_clicks([(100, 104)]), _clicks(after)]
    with patch.object(score.defect_impulses, "click_events", side_effect=detections):
        row = score.kind_row(audio, audio, audio, [], 48000, "click", "sample.wav", False, {})
    assert row["new"] == expected


def _clicks(spans):
    return [{"start": start, "end": end, "meta": {"audible": True}} for start, end in spans]
