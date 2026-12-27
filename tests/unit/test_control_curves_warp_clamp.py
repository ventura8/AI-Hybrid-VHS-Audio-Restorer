"""With the wow warp on, `per_frame` clamps each frame to its piece's rows on the raw tape, where it reads them."""

import numpy as np

from modules import analysis_timeline, control_curves, wow_warp

RATE, HOP, COUNT = 48000, 4800, 200
CUT = 50 * HOP


def _timeline(stretch):
    """Two pieces not next to each other (rows 0-50, then 150-200) on a tape whose corrected sample x lies at x / stretch
    on the raw tape."""
    span = float(COUNT * HOP)
    warp = wow_warp.Warp(RATE, [(0, COUNT * HOP, np.array([0.0, span]), np.array([0.0, span * stretch]))])
    rows = {"level_db": np.full(COUNT, -20.0)}
    pieces = [(0, CUT, 0), (150 * HOP, COUNT * HOP, CUT)]
    return analysis_timeline.Timeline(RATE, HOP, rows, np.array([1e3]), np.array([]), pieces, warp)


def _first_piece(stretch):
    timeline = _timeline(stretch)
    times = np.arange(0, CUT, 64) / RATE
    values = control_curves.per_frame(timeline, np.arange(COUNT, dtype=np.float64), None, times)
    raw = timeline.tape_samples(times) / HOP
    return values, raw, timeline.warp.inverse(np.array([CUT - 1.0]), RATE)[0]


def test_frames_never_read_past_their_piece_raw_end():
    _values, _raw, last = _first_piece(1.1)
    values, raw, _last = _first_piece(1.1)
    assert np.allclose(values, np.clip(raw, 0.5, None) - 0.5)
    assert np.max(values) < last / HOP


def test_frames_do_not_freeze_before_their_piece_raw_end():
    values, raw, last = _first_piece(0.9)
    moving = raw < last // HOP + 0.5
    assert np.allclose(values[moving & (raw > 0.5)], raw[moving & (raw > 0.5)] - 0.5)
    assert np.all(np.diff(values[moving]) >= 0.0)
    assert np.max(values) > 54.9


def test_no_warp_keeps_the_corrected_edges():
    timeline = _timeline(1.0)
    timeline.warp = None
    times = np.arange(0, 2 * CUT, 64) / RATE
    low, high = control_curves._piece_rows(timeline, times)
    assert set(np.unique(low)) == {0.5, 150.5}
    assert set(np.unique(high)) == {49.5, 199.5}
