"""The emptied pauses of a tape whose other pauses need no fill (modules/pause_dead.py)."""

from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from modules import pause_dead, pause_floor

RATE = 8000
HOLE = slice(int(10.0 * RATE), int(10.4 * RATE))


def _tape(tmp_path, hole_level=0.0):
    """A source with quiet pauses every other second, and a restored copy 6 dB up whose one pause at 10 s is emptied."""
    rng = np.random.default_rng(3)
    source = rng.normal(0.0, 0.1, 40 * RATE)
    for second in range(0, 40, 2):
        source[slice(second * RATE, second * RATE + RATE * 2 // 5)] *= 0.01
    restored = 2.0 * source
    restored[HOLE] *= hole_level
    paths = tmp_path / "source.wav", tmp_path / "restored.wav"
    for path, samples in zip(paths, (source, restored)):
        sf.write(path, samples, RATE, subtype="FLOAT")
    return paths


def _run(paths, tmp_path, **settings):
    with patch.multiple(pause_floor, ENABLE_PAUSE_FLOOR=True, PAUSE_FLOOR_SUPPRESSED_ONLY=True, **settings):
        return pause_floor.apply_when_needed(*paths, tmp_path)


def _rms_db(samples):
    return 20.0 * np.log10(np.sqrt(np.mean(np.square(samples))) + 1e-12)


def _filled(tmp_path):
    """The source, the restored copy and the filled one, as samples."""
    paths = _tape(tmp_path)
    return [sf.read(path)[0] for path in (*paths, _run(paths, tmp_path))]


def test_one_emptied_pause_is_filled_with_room_tone(tmp_path):
    source, restored, filled = _filled(tmp_path)
    inside = slice(HOLE.start + 800, HOLE.stop - 800)
    assert _rms_db(restored[inside]) < -200.0
    # 18 dB under the source's own pause at the restored programme's level (+6 dB), and of its noise only the quarter
    # below 1 kHz (-6 dB): no hiss.
    assert _rms_db(filled[inside]) - _rms_db(source[inside]) == pytest.approx(-18.0, abs=1.5)


def test_every_sample_outside_the_pause_stays(tmp_path):
    _source, restored, filled = _filled(tmp_path)
    for outside in (slice(0, HOLE.start - 400), slice(HOLE.stop + 400, None)):
        assert np.array_equal(filled[outside], restored[outside])


def test_switched_off_the_tape_is_left_as_it_is(tmp_path):
    paths = _tape(tmp_path)
    assert _run(paths, tmp_path, PAUSE_FLOOR_DEAD_PAUSES=False) == paths[1]


def test_a_pause_that_is_only_quieter_is_not_touched(tmp_path):
    paths = _tape(tmp_path, hole_level=0.1)
    assert _run(paths, tmp_path) == paths[1]


def test_a_source_that_is_silent_there_too_stays_silent(tmp_path):
    paths = _tape(tmp_path)
    source, rate = sf.read(paths[0])
    source[HOLE] = 0.0
    sf.write(paths[0], source, rate, subtype="FLOAT")
    assert _run(paths, tmp_path) == paths[1]


def test_short_dips_and_loud_frames_are_not_dead():
    target = np.ones(30)
    restored = np.ones(30)
    restored[2:6] = 0.0
    restored[10:15] = 0.0
    restored[20:28] = 0.0
    quiet = np.ones(30, dtype=bool)
    quiet[20:28] = False
    restored[10] = 0.1  # exactly 20 dB under
    target[29] = 0.0
    assert np.flatnonzero(pause_dead.dead_frames(restored, target, quiet)).tolist() == [10, 11, 12, 13, 14]
