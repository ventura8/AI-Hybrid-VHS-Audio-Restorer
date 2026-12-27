"""The suppressor's settings over time (`two_pass_control_curves`): the bounded table and the curves it reads."""

import numpy as np
import pytest

from modules import analysis_timeline, control_curves, pause_floor, reference_suppress, utils
from modules.vhs_analysis import ROUTES
from tests.unit.test_tracked_print import SETTINGS, _plain, _samples, _synthetic, _tape

ALL_ROUTES = ROUTES


@pytest.fixture(autouse=True)
def _quiet_log(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "LOG_FILE", tmp_path / "session_log.txt")
    monkeypatch.delenv("AI_RESTORE_EVENT_LOG", raising=False)


def _table(routes=("speech",), **cell):
    """The default table with the cells of `routes`, at every audibility, moved by `cell`."""
    table = control_curves.default_table()
    for route, level in table:
        if route in routes:
            table[(route, level)] = dict(cell)
    return table


def test_the_shipped_table_holds_today_s_constants():
    timeline = _synthetic()
    assert control_curves.bounded(control_curves.TABLE) == control_curves.default_table()
    assert control_curves.offset_rows(timeline, "noise_bias") is None
    assert control_curves.suppressor_curves(timeline, np.arange(10), SETTINGS) == {"noise_bias": None, "gain_floor_db": None}
    assert control_curves.fill_curve(timeline, np.arange(5) * 0.02, 18.0) is None


def test_the_shipped_table_s_digest_is_the_default_table_s():
    assert control_curves.digest() == control_curves.digest(control_curves.default_table())
    assert sorted(control_curves.default_table()[("speech", "loud")]) == sorted(control_curves.KNOBS)


def test_a_cell_s_offsets_are_bounded_and_the_curve_held_within_its_limits():
    table = _table(noise_bias=10.0, gain_floor_db=-50.0)
    assert control_curves.bounded(table)[("speech", "loud")] == {"noise_bias": 3.0, "gain_floor_db": -10.0, "fill_db": 0.0}
    curves = control_curves.suppressor_curves(_synthetic(), np.arange(10), {"noise_bias": 6.0, "gain_floor_db": -35.0}, table)
    assert np.allclose(curves["noise_bias"], 8.0)
    assert np.allclose(curves["gain_floor_db"], -40.0)
    assert control_curves.digest(table) != control_curves.digest()


def test_the_curve_follows_the_class_and_glides_between_sections():
    timeline = _synthetic()
    timeline.rows["route"][150:] = 3.0
    curve = control_curves.curve(timeline, np.arange(300), "noise_bias", 1.0, _table(noise_bias=2.0))
    assert curve[0] == 3.0
    assert curve[-1] == 1.0
    # Smoothed over SMOOTH_S (5 rows): the step spreads over the rows either side of it.
    assert 1.0 < curve[150] < 3.0
    assert curve[146] == 3.0
    assert curve[154] == 1.0


def test_hiss_audibility_reads_the_hiss_over_the_loud_rows():
    timeline = _synthetic()
    timeline.rows["floor_db"][:, 1:] = -40.0
    timeline.rows["floor_db"][100:, 1:] = -70.0
    classes = control_curves.audibility_classes(timeline)
    assert classes[0] == "loud"
    assert classes[-1] == "faint"


def test_the_reference_suppressor_reads_a_learned_bias_per_frame(tmp_path, monkeypatch):
    source, restored, audio_dir = _tape(tmp_path, gains=(1.0, 1.0))
    monkeypatch.setattr(reference_suppress, "TWO_PASS_CONTROL_CURVES", True)
    monkeypatch.setattr(control_curves, "TABLE", _table(routes=ALL_ROUTES, noise_bias=2.0))
    plain = _plain(tmp_path, source, restored)
    curved = _samples(reference_suppress.suppress(source, restored, audio_dir, SETTINGS))
    # A stronger bias takes more of the leaked hiss.
    assert np.mean(curved**2) < np.mean(plain**2)


def test_the_pause_fill_reads_its_depth_per_frame_only_with_the_key_and_a_moved_table(tmp_path, monkeypatch):
    analysis_dir = tmp_path / "two_pass" / "render"
    _tape(tmp_path, gains=(1.0, 1.0))
    analysis_timeline.write(analysis_dir, tmp_path, [(0, 30 * 44100, 0)])
    profile = pause_floor.configured()
    assert pause_floor.with_curve(profile, analysis_dir, 100, (882, 44100)) is profile
    monkeypatch.setattr(pause_floor, "TWO_PASS_CONTROL_CURVES", True)
    assert pause_floor.with_curve(profile, analysis_dir, 100, (882, 44100)) is profile
    assert pause_floor.with_curve(profile, tmp_path / "elsewhere", 100, (882, 44100)) is profile


def test_a_moved_table_gives_the_pause_fill_a_depth_per_frame(tmp_path, monkeypatch):
    analysis_dir = tmp_path / "two_pass" / "render"
    _tape(tmp_path, gains=(1.0, 1.0))
    analysis_timeline.write(analysis_dir, tmp_path, [(0, 30 * 44100, 0)])
    profile = pause_floor.configured()
    monkeypatch.setattr(pause_floor, "TWO_PASS_CONTROL_CURVES", True)
    monkeypatch.setattr(control_curves, "TABLE", _table(routes=ALL_ROUTES, fill_db=6.0))
    curved = pause_floor.with_curve(profile, analysis_dir, 100, (882, 44100))
    assert len(curved.fill_curve) == 100
    assert max(curved.fill_curve) <= profile.fill_db + 6.0
    assert pause_floor._curve_tag(curved).startswith("_cc")
    assert pause_floor._curve_tag(profile) == ""


def test_the_pause_fill_target_reads_the_curve_on_the_aligned_frames():
    profile = pause_floor.configured()._replace(target="cluster", fill_curve=tuple([6.0] * 2 + [20.0] * 8))
    env = pause_floor.Envelopes(*(np.ones(8),) * 4, np.ones(8), -2)
    assert np.allclose(pause_floor._fill_db(env, profile), 20.0)
    target, gain_db = pause_floor._target(env, profile)
    assert gain_db is None
    assert np.allclose(target, 10.0 ** (-1.0))
    assert pause_floor._fill_db(env, profile._replace(fill_curve=None)) == profile.fill_db


def test_the_loud_percentile_leaves_out_silent_and_failed_rows():
    values = np.array([-20.0, -30.0, -np.inf, np.nan, -25.0])
    assert control_curves.finite_percentile(values, 50) == np.percentile([-20.0, -30.0, -25.0], 50)
    assert control_curves.finite_percentile(np.array([-np.inf, np.nan]), 50) == 0.0
    finite = np.array([-20.0, -30.0], dtype=np.float32)
    assert control_curves.finite_percentile(finite, 95) == np.percentile(finite, 95)


def test_a_nan_hiss_row_reads_inaudible_not_loud(monkeypatch):
    timeline = _synthetic()
    readings = np.array([np.nan, -70.0, -50.0, -40.0, -10.0, np.nan])
    monkeypatch.setattr(control_curves, "audibility", lambda _timeline: readings)
    classes = control_curves.audibility_classes(timeline)
    assert list(classes) == ["inaudible", "inaudible", "faint", "audible", "loud", "inaudible"]
