"""The control curves glide over a join between tape pieces and keep a contiguous render's bytes."""

import numpy as np

from modules import analysis_timeline, control_curves, control_table

RATE, HOP, COUNT = 48000, 4800, 200
SETTINGS = {"noise_bias": 1.0, "gain_floor_db": -20.0}


def _timeline(pieces):
    rows = {"level_db": np.full(COUNT, -20.0), "floor_db": np.full((COUNT, 3), -70.0), "route": np.array([1] * 100 + [0] * 100)}
    return analysis_timeline.Timeline(RATE, HOP, rows, np.array([1e3, 4e3, 8e3]), np.array([]), pieces)


def _times():
    return np.arange(0, 10.0, 1024 / RATE)


def _ramp_step():
    """The largest share of a step one frame may take under the ramp."""
    times = _times()
    kernel = np.hanning(int(round(control_curves.RAMP_S / (times[1] - times[0]))) + 2)[1:-1]
    return kernel.max() / kernel.sum()


def _old_curve(timeline, rows, table):
    offsets = control_curves.offset_rows(timeline, "noise_bias", table)
    return np.clip(1.0 + offsets[rows], *control_curves.LIMITS["noise_bias"])


def test_joined_pieces_ramp():
    timeline = _timeline([(0, 50 * HOP, 0), (150 * HOP, 200 * HOP, 50 * HOP)])
    times = _times()
    table = control_table.parse_table("speech.faint noise_bias=2")
    out = control_curves.suppressor_curves(timeline, timeline.rows_at(times), SETTINGS, table, times)["noise_bias"]
    assert np.max(np.abs(np.diff(out))) <= 2.0 * _ramp_step() + 1e-9


def test_contiguous_keeps_bytes():
    for pieces in ([(0, COUNT * HOP, 0)], [(0, 100 * HOP, 0), (100 * HOP, COUNT * HOP, 100 * HOP)]):
        timeline = _timeline(pieces)
        times = _times()
        rows = timeline.rows_at(times)
        table = control_table.parse_table("speech.faint noise_bias=2")
        out = control_curves.suppressor_curves(timeline, rows, SETTINGS, table, times)["noise_bias"]
        assert out.tobytes() == _old_curve(timeline, rows, table).tobytes()


def test_zero_table_is_none():
    timeline = _timeline([(0, 50 * HOP, 0), (150 * HOP, 200 * HOP, 50 * HOP)])
    times = _times()
    curves = control_curves.suppressor_curves(timeline, timeline.rows_at(times), SETTINGS, control_table.default_table(), times)
    assert curves == {"noise_bias": None, "gain_floor_db": None}
    assert control_curves.fill_curve(timeline, times, 18.0, control_table.default_table()) is None


def test_fill_curve_ramps_join():
    timeline = _timeline([(0, 50 * HOP, 0), (150 * HOP, 200 * HOP, 50 * HOP)])
    out = control_curves.fill_curve(timeline, _times(), 18.0, control_table.parse_table("speech.faint fill_db=6"))
    assert np.max(np.abs(np.diff(out))) <= 6.0 * _ramp_step() + 1e-9


def test_nan_median_odd_and_nan():
    values = np.array([1.0, np.nan, np.nan, 5.0, 2.0, 3.0, np.nan])
    out = control_curves.nan_median(values, 2)
    assert out[1] == 1.0 and out[2] == 5.0 and out[6] == 3.0
    assert np.isnan(control_curves.nan_median(np.full(3, np.nan), 3)).all()
    clean = np.arange(9.0)
    assert np.array_equal(control_curves.nan_median(clean, 4), control_curves.scipy.ndimage.median_filter(clean, 5, mode="nearest"))
    assert control_curves._odd(10) == 11 and control_curves._odd(11) == 11


def test_ramp_single_frame():
    assert control_curves.ramp(np.array([2.0]), np.array([0.0]))[0] == 2.0
    assert not control_curves._joined(_timeline([(0, HOP, 0)]), None)
