"""Each click's audibility at ear v4's critical level (modules/defect_audibility.py)."""

import numpy as np
import pytest

from modules import defect_audibility, defect_impulses
from modules.ear import hiss_floor
from tests.unit.defect_audio import RATE, fields, found, noise, with_clicks


def test_clicks_in_hiss_are_audible(tmp_path):
    audio, _truth = with_clicks(2, count=10)
    clicks = found(tmp_path, audio, "click")
    assert {audible for (audible,) in fields(clicks, "audible")} == {True}
    assert min(nmr for (nmr,) in fields(clicks, "nmr_db")) > defect_audibility.AUDIBLE_NMR_DB


def _masked_click(level):
    """A loud low programme with one small click whose error stands far out of its spread but under the mask."""
    time = np.arange(RATE) / RATE
    rng = np.random.default_rng(0)
    programme = 0.5 * np.sin(2 * np.pi * 220.0 * time) + rng.normal(0.0, 1e-4, RATE)
    programme[RATE // 2] += level
    return programme


def test_a_small_click_under_loud_programme_is_masked():
    offset_db = defect_audibility.spl_offset_db(0.125)
    quiet = defect_impulses.click_events(_masked_click(0.003), RATE, 0, (0, RATE), 0, offset_db)
    loud = defect_impulses.click_events(_masked_click(0.3), RATE, 0, (0, RATE), 0, offset_db)
    assert [event["meta"]["audible"] for event in quiet] == [False]
    assert [event["meta"]["audible"] for event in loud] == [True]


def test_without_a_level_no_audibility_is_read():
    (event,) = defect_impulses.click_events(_masked_click(0.3), RATE, 0, (0, RATE), 0)
    assert "audible" not in event["meta"]


def test_the_loud_frames_play_at_the_critical_level():
    powers = defect_audibility.frame_powers(noise(1, 2.0, 2))
    assert len(powers) == 2 * RATE // 1024
    assert defect_audibility.spl_offset_db(defect_audibility.loud_power(powers)) == pytest.approx(
        hiss_floor.L_CRIT_DB - 10 * np.log10(np.mean(powers[powers >= np.percentile(powers, 70)])), abs=1e-6
    )
    assert defect_audibility.loud_power([]) == pytest.approx(1e-20)
