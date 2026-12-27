"""The control curves glide frame by frame between pass 1's rows, and a clipped table offset is logged."""

import logging

import numpy as np

from modules import analysis_timeline, control_curves, control_table, reference_suppress

RATE, HOP, COUNT = 48000, 4800, 200


def _timeline():
    """Speech rows up to 10 s, silence after: two cells meeting at one row."""
    rows = {"level_db": np.full(COUNT, -20.0), "floor_db": np.full((COUNT, 3), -70.0), "route": np.array([1] * 100 + [0] * 100)}
    return analysis_timeline.Timeline(RATE, HOP, rows, np.array([1e3, 4e3, 8e3]), np.array([]), [(0, COUNT * HOP, 0)])


def _curve(times):
    timeline = _timeline()
    table = control_table.parse_table("speech.faint fill_db=-12; silence.faint fill_db=12")
    return control_curves.fill_curve(timeline, times, 18.0, table)


def _row_curve(times):
    timeline = _timeline()
    offsets = control_curves.offset_rows(
        timeline, "fill_db", control_table.parse_table("speech.faint fill_db=-12; silence.faint fill_db=12")
    )
    return 18.0 + offsets[timeline.rows_at(times)]


def test_curve_glides_per_frame_between_two_cells():
    times = np.arange(0, 20.0, 256 / RATE)
    out, stair = _curve(times), _row_curve(times)
    span = (times > 9.0) & (times < 11.0)
    assert np.all(np.diff(out[span]) >= 0.0)
    row_step = np.max(np.abs(np.diff(stair)))
    frame_step = np.max(np.abs(np.diff(out)))
    assert row_step > 4.0
    assert frame_step < row_step / 10.0


def test_curve_without_times_reads_rows():
    timeline = _timeline()
    offsets = np.linspace(0.0, 1.0, COUNT)
    rows = np.array([0, 5, 199])
    assert np.array_equal(control_curves.per_frame(timeline, offsets, rows), offsets[rows])


def test_padded_last_frame_holds_the_last_played_row():
    timeline = _timeline()
    timeline.pieces = [(0, 100 * HOP, 0)]
    times = np.array([480000, 480256]) / RATE
    offsets = np.arange(COUNT, dtype=np.float64)
    out = control_curves.per_frame(timeline, offsets, timeline.rows_at(times), times)
    np.testing.assert_array_equal(out, [99.0, 99.0])


def test_clipped_offset_is_logged(caplog):
    with caplog.at_level(logging.WARNING, logger=control_table.__name__):
        table = control_table.parse_table("speech.loud noise_bias=5; music.faint gain_floor_db=-20")
    assert table[("speech", "loud")]["noise_bias"] == 3.0
    assert table[("music", "faint")]["gain_floor_db"] == -10.0
    text = caplog.text
    assert (("speech.loud noise_bias=5" in text), ("clipped to 3" in text), ("music.faint gain_floor_db=-20" in text)) == (True, True, True)
    assert "clipped to -10" in text


def test_in_bounds_table_logs_nothing(caplog):
    with caplog.at_level(logging.WARNING, logger=control_table.__name__):
        control_table.parse_table("speech.loud noise_bias=2")
    assert not caplog.records


def test_digest_holds_the_used_value():
    clipped = control_table.parse_table("speech.loud noise_bias=5")
    assert control_curves.digest(clipped) == control_curves.digest(control_table.parse_table("speech.loud noise_bias=3"))


def test_reference_ramp_odd_width_is_centred():
    step = reference_suppress.RAMP_S / 4
    times = np.arange(200) * step
    values = np.zeros(200)
    values[100:] = 1.0
    out = reference_suppress.ramp(values, times)
    assert np.allclose(out[:100] + out[::-1][:100], 1.0)
    assert np.array_equal(out, control_curves.ramp(values, times))


def test_frames_near_a_cut_hold_their_own_piece_edge_row():
    """Pieces [(0, 10 hop, 0), (50 hop, 60 hop, 10 hop)]: the frames at tape 9.6-10 hop hold row 9, never reading
    toward row 10 (dropped tape); the second piece's first half row holds row 50."""
    rows = {"level_db": np.full(COUNT, -20.0), "floor_db": np.full((COUNT, 3), -70.0), "route": np.zeros(COUNT, dtype=int)}
    pieces = [(0, 10 * HOP, 0), (50 * HOP, 60 * HOP, 10 * HOP)]
    timeline = analysis_timeline.Timeline(RATE, HOP, rows, np.array([1e3, 4e3, 8e3]), np.array([]), pieces)
    offsets = np.arange(COUNT, dtype=np.float64)
    times = np.array([9.6, 9.8, 9.99, 10.0, 10.2]) * HOP / RATE
    out = control_curves.per_frame(timeline, offsets, None, times)
    assert np.allclose(out, [9.0, 9.0, 9.0, 50.0, 50.0])
    inside = control_curves.per_frame(timeline, offsets, None, np.array([5.0, 15.0]) * HOP / RATE)
    assert np.allclose(inside, [4.5, 54.5])
