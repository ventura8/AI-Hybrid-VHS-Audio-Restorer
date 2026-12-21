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
    with patch.object(score.defect_impulses, "click_events", side_effect=detections + [[], []]):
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
    with patch.object(score.defect_impulses, "click_events", side_effect=[[], _clicks([(8000, 8004)]), [], []]):
        assert score._new_audible(damaged, repaired, events, rate, 100.0) == 1


def test_hum_refuses_an_excerpt_too_short_for_both_votes():
    with pytest.raises(ValueError, match="two 2 s spans"):
        inject.inject(np.zeros((39999, 2)), 8000, "hum")


def test_right_only_clip_counts_without_downmixing():
    clean = np.zeros((4800, 2), dtype=np.float32)
    clean[1000:1010, 1] = 0.9
    damaged, events = inject.inject(clean, 48000, "clip")
    assert [event["channel"] for event in events] == [1]
    row = score.kind_row(clean, damaged, damaged, events, 48000, "clip", "right.wav", False, {})
    assert row["audible"] == 1
    assert row["cleared"] == 0
    assert row["err_before"] < 0


def test_other_channel_cannot_supply_a_detection_or_be_changed():
    clean = np.zeros((4800, 2), dtype=np.float32)
    clean[1000:1010, 1] = 0.9
    damaged, events = inject.inject(clean, 48000, "clip")
    assert not score._detected_overlap(events[0], {"events": [dict(events[0], channel=0)]})
    changed = damaged.copy()
    changed[1000, 0] = 0.1
    assert not score._untouched(damaged, changed, events, 48000)


def test_empty_measurement_cannot_pass():
    assert not score.passed({})
    assert not score.passed({"kinds": {"clip": score.summarise([], "clip")}})


def test_opposite_polarity_clicks_cannot_cancel_in_measurement():
    before = np.zeros((48000, 2), dtype=np.float32)
    after = before.copy()
    after[24000] = (0.9, -0.9)
    assert score._new_audible(before, after, [], 48000, 100.0) == 2
    mapped = [{"type": "clip", "channel": 1, "start": 23990, "end": 24010}]
    assert score._new_audible(before, after, mapped, 48000, 100.0) == 1


@pytest.mark.parametrize("polarity", [-1, 1])
def test_one_rebuilt_peak_does_not_clear_a_distant_plateau(polarity):
    clean = np.zeros((48000, 1), dtype=np.float32)
    clean[1000:1010] = clean[35000:35010] = polarity * 0.9
    damaged, events = inject.inject(clean, 48000, "clip")
    trial = damaged.copy()
    trial[1000:1010, 0] = polarity * np.linspace(0.61, 0.65, 10)
    trial[35000, 0] += 0.0001
    row = score.kind_row(clean, damaged, trial, events, 48000, "clip", "sample.wav", False, {})
    assert row["audible"] == 2
    assert row["events"][1]["after"] > 0
    assert row["cleared"] <= 1


def test_slow_crest_restored_exactly_does_not_count_as_damage():
    clean = np.zeros((4800, 1), dtype=np.float32)
    clean[1000:1010, 0] = [0.6001, 0.6003, 0.6009, 0.63, 0.7, 0.68, 0.65, 0.61, 0.604, 0.602]
    damaged, events = inject.inject(clean, 48000, "clip")
    assert not score._plateau_remains(clean, damaged, clean, events[0])
    assert score._plateau_remains(clean, damaged, damaged, events[0])


def test_moved_flat_top_is_still_audible_under_a_taller_crest():
    clean = np.zeros((48000, 1), dtype=np.float32)
    clean[1000:1010] = clean[35000:35010] = 0.9
    damaged, events = inject.inject(clean, 48000, "clip")
    trial = damaged.copy()
    trial[1000:1010] = 0.65
    trial[35000:35010] = 0.602
    row = score.kind_row(clean, damaged, trial, events, 48000, "clip", "sample.wav", False, {})
    assert row["err_after"] < row["err_before"]
    assert row["audible"] == 2
    assert row["cleared"] == 0


def test_shared_dropout_depth_does_not_depend_on_stereo_polarity():
    rate = 48000
    tone = 0.2 * np.sin(2 * np.pi * 1000 * np.arange(rate) / rate)
    clean = np.column_stack((tone, -tone))
    damaged = clean.copy()
    damaged[20000:20096] = 0
    event = inject.event("dropout", 20000, 20096, 40.0)
    depth = score.excess(damaged, event, rate, 100)
    assert depth > 0
    assert score.excess(clean, event, rate, 100) == 0
    damaged[:, 1] *= -1
    assert score.excess(damaged, event, rate, 100) == pytest.approx(depth)
