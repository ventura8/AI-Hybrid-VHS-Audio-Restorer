"""Regression tests for new audible clicks in the verified repair score."""

from unittest.mock import patch

import numpy as np
import pytest

from scripts import measure_verified_inject as inject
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


def test_hum_checks_clean_margins_and_new_clicks_inside_hum():
    rate = 8000
    clean = np.zeros((6 * rate, 2), dtype=np.float32)
    damaged, events = inject.inject(clean, rate, "hum")
    assert [(event["start"], event["end"]) for event in events] == [(4000, 24000), (24000, 44000)]
    np.testing.assert_array_equal(damaged[:4000], clean[:4000])
    np.testing.assert_array_equal(damaged[44000:], clean[44000:])
    repaired = clean.copy()
    assert score._untouched(damaged, repaired, events, rate)
    repaired[800] = 0.9
    assert not score._untouched(damaged, repaired, events, rate)
    with patch.object(score.defect_impulses, "click_events", side_effect=[[], _clicks([(8000, 8004)])]):
        assert score._new_audible(damaged, repaired, events, rate, 100.0) == 1


def test_hum_refuses_an_excerpt_too_short_for_both_votes():
    with pytest.raises(ValueError, match="two 2 s spans"):
        inject.inject(np.zeros((39999, 2)), 8000, "hum")
