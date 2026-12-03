"""Blocked gain curves: every slice equals the whole-tape curve the three stages built before, to the bit.

The references below are the stages' whole-array `gain_curve` bodies as they stood at
84c426a1; the files each stage writes through the blocked curve are compared byte for
byte with the files written through those references.
"""

from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from modules import blocked_curve, pause_floor, plosive_tamer, sibilant_guard

RATE = 44100
BLOCK = 1 << 20
LENGTHS = (1, 2, 7, 1000, BLOCK - 1, BLOCK, BLOCK + 1, 2 * BLOCK + 37)


def _smoothed(curve, ramp, length, snap):
    """The whole-array smoothing the three stages shared."""
    kernel = np.hanning(ramp + 2)[1:-1]
    padded = np.pad(curve, ramp, mode="edge")
    smoothed = np.convolve(padded, kernel / kernel.sum(), mode="same")[slice(ramp, ramp + length)]
    smoothed[np.abs(smoothed - snap) < 1e-9] = snap
    return smoothed


def _plosive_whole(events, low_db, baseline, length, rate):
    hop_gain = np.ones(len(low_db), dtype=np.float64)
    for start, stop in events:
        first, last = start // plosive_tamer.HOP, stop // plosive_tamer.HOP
        hop_gain[first:last] = np.minimum(1.0, 10.0 ** ((baseline[first] - low_db[first:last]) / 20.0))
    centres = (np.arange(len(low_db)) + 0.5) * plosive_tamer.HOP
    gain = np.interp(np.arange(length), centres, hop_gain)
    return _smoothed(gain, max(int(plosive_tamer.RAMP_MS * rate / 1000.0), 1), length, 1.0)


def _sibilant_whole(events, length, rate, mix):
    weight = np.zeros(length, dtype=np.float64)
    for start, stop in events:
        weight[start:stop] = mix
    return _smoothed(weight, max(int(sibilant_guard.RAMP_MS * rate / 1000.0), 1), length, 0.0)


def _pause_whole(frame_gain, length, frame, rate):
    centres = (np.arange(len(frame_gain)) + 0.5) * frame
    gain = np.interp(np.arange(length), centres, frame_gain)
    return _smoothed(gain, max(int(pause_floor.FRAME_S * rate), 1), length, 0.0)


def _events(length, rng, count=12):
    """Spans scattered over the tape, some overlapping, some past its end, one at each edge."""
    starts = np.sort(rng.integers(0, max(length, 1), count))
    spans = [(int(s), int(s + rng.integers(1, 9000))) for s in starts]
    return spans + [(0, min(length, 500)), (max(length - 300, 0), length + 50), (10, 10)]


def _plosive_inputs(length, rng):
    hops = length // plosive_tamer.HOP + 1
    low_db = rng.normal(-40.0, 8.0, hops)
    baseline = np.full(hops, -45.0)
    events = [(s - s % plosive_tamer.HOP, e) for s, e in _events(length, rng)]
    return events, low_db, baseline


def _pause_inputs(length, rng, frame=882):
    gains = np.clip(rng.normal(0.2, 0.4, length // frame + 1), 0.0, 1.0)
    gains[rng.random(len(gains)) < 0.5] = 0.0
    return gains, frame


def _spans(length):
    """Block-sized spans, a few odd ones, and the whole curve."""
    spans = [(start, min(start + BLOCK, length)) for start in range(0, length, BLOCK)]
    spans += [(0, length), (length // 3, length // 3 + 1), (max(length - 3, 0), length), (length // 2, length)]
    return spans


def _assert_equal(blocked, whole, length):
    assert len(blocked) == length
    for start, stop in _spans(length):
        assert np.array_equal(blocked[start:stop], whole[start:stop]), (length, start, stop)
    assert np.array_equal(np.asarray(blocked), whole)


@pytest.mark.parametrize("length", LENGTHS)
def test_plosive_curve_equals_whole(length):
    """The plosive tamer's blocked gain equals its whole curve."""
    events, low_db, baseline = _plosive_inputs(length, np.random.default_rng(length))
    blocked = plosive_tamer.gain_curve(events, low_db, baseline, length, RATE)
    _assert_equal(blocked, _plosive_whole(events, low_db, baseline, length, RATE), length)


@pytest.mark.parametrize("length", LENGTHS)
@pytest.mark.parametrize("rate", (RATE, 48000))
def test_sibilant_curve_equals_whole(length, rate):
    """The sibilant guard's blocked weight equals its whole curve at both rates."""
    events = _events(length, np.random.default_rng(length + 1))
    _assert_equal(sibilant_guard.gain_curve(events, length, rate, 0.7), _sibilant_whole(events, length, rate, 0.7), length)


def test_sibilant_curve_without_events_is_zero():
    """No events, no weight."""
    assert np.array_equal(np.asarray(sibilant_guard.gain_curve([], 5000, RATE, 0.7)), np.zeros(5000))


@pytest.mark.parametrize("length", LENGTHS)
def test_pause_curve_equals_whole(length):
    """The pause floor's blocked gain equals its whole curve."""
    gains, frame = _pause_inputs(length, np.random.default_rng(length + 2))
    _assert_equal(pause_floor.gain_curve(gains, length, frame, RATE), _pause_whole(gains, length, frame, RATE), length)


def test_empty_and_reversed_slices_are_empty():
    """An empty or reversed slice is empty; the array view takes a dtype."""
    curve = pause_floor.gain_curve(np.ones(4), 3000, 882, RATE)
    assert curve[10:10].size == 0
    assert curve[20:10].size == 0
    assert np.asarray(curve, dtype=np.float32).dtype == np.float32


def test_interp_at_matches_numpy_past_both_ends():
    """The bracketed interpolation keeps numpy's end values."""
    centres = np.array([10.0, 20.0, 30.0])
    values = np.array([0.5, 1.0, 0.25])
    samples = np.arange(0, 45)
    assert np.array_equal(blocked_curve.interp_at(samples, centres, values), np.interp(samples, centres, values))


def _stereo(path, length, seed):
    rng = np.random.default_rng(seed)
    sf.write(str(path), rng.normal(0.0, 0.1, (length, 2)).astype(np.float32), RATE, subtype="FLOAT")
    return path


@pytest.mark.parametrize("length", (BLOCK - 1, BLOCK + 1, 2 * BLOCK + 37))
def test_written_files_equal_whole_curve_files(tmp_path, length):
    """Each stage writes the same samples through the blocked curve as through the whole one."""
    rng = np.random.default_rng(length + 3)
    source = _stereo(tmp_path / "source.wav", length, 1)
    restored = _stereo(tmp_path / "restored.wav", length, 2)
    events, low_db, baseline = _plosive_inputs(length, rng)
    sib_events = _events(length, rng)
    gains, frame = _pause_inputs(length, rng)
    pause_whole = _pause_whole(gains, length, frame, RATE)

    plosive_tamer.tame_file(source, tmp_path / "p_blocked.wav", events, low_db, baseline)
    sibilant_guard.guard_file(source, restored, tmp_path / "s_blocked.wav", sib_events, 0.7, 6000.0)
    pause_floor.fill_file(source, restored, tmp_path / "f_blocked.wav", pause_floor.gain_curve(gains, length, frame, RATE))
    with (
        patch("modules.plosive_tamer.gain_curve", _plosive_whole),
        patch("modules.sibilant_guard.gain_curve", _sibilant_whole),
    ):
        plosive_tamer.tame_file(source, tmp_path / "p_whole.wav", events, low_db, baseline)
        sibilant_guard.guard_file(source, restored, tmp_path / "s_whole.wav", sib_events, 0.7, 6000.0)
    pause_floor.fill_file(source, restored, tmp_path / "f_whole.wav", pause_whole)

    for stage in ("p", "s", "f"):
        assert _samples(tmp_path / f"{stage}_blocked.wav") == _samples(tmp_path / f"{stage}_whole.wav"), stage


def _samples(path):
    """A file's float32 samples as bytes: libsndfile's PEAK chunk stamps the write time, so whole files differ there."""
    return sf.read(str(path), dtype="float32", always_2d=True)[0].tobytes()
