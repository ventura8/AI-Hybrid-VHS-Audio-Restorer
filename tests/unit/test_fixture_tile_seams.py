"""The opt-in equal-power crossfade of the fixtures' tiled tape noise (`--tile-crossfade-ms`)."""

import numpy as np
import pytest

from scripts.realistic_defects import TARGET_RATE, inject_tape_noise, set_tile_crossfade, tile_noise


@pytest.fixture(name="window")
def fixture_window():
    """A 1 s white-noise window, the stand-in for one bank entry."""
    return np.random.default_rng(3).normal(0.0, 1.0, TARGET_RATE).astype(np.float32)


@pytest.fixture(autouse=True)
def fixture_reset():
    """Every test starts and ends on the calibrated butt join."""
    set_tile_crossfade(0.0)
    yield
    set_tile_crossfade(0.0)


def test_default_keeps_the_butt_join(window):
    """Off, the tiling is np.tile's, so every calibrated fixture keeps its bytes."""
    np.testing.assert_array_equal(tile_noise(window, 3 * TARGET_RATE + 5), np.tile(window, 4))


def test_long_enough_window_is_returned_as_is(window):
    """No repeat is needed, so nothing is joined."""
    set_tile_crossfade(0.02)
    assert tile_noise(window, 100) is window


def test_crossfade_covers_the_length_and_keeps_the_body(window):
    """The copies overlap by the fade; outside the seams the samples are the window's own."""
    set_tile_crossfade(0.02)
    overlap = int(0.02 * TARGET_RATE)
    tiled = tile_noise(window, 3 * TARGET_RATE)
    assert len(tiled) >= 3 * TARGET_RATE
    assert tiled.dtype == window.dtype
    np.testing.assert_array_equal(tiled[: TARGET_RATE - overlap], window[:-overlap])
    step = TARGET_RATE - overlap
    middle = slice(step + overlap, 2 * step)
    np.testing.assert_array_equal(tiled[middle], window[overlap:-overlap])


def test_crossfade_keeps_the_level(window):
    """Equal power: the seams hold the window's power, so the calibrated margin does not move."""
    set_tile_crossfade(0.05)
    tiled = tile_noise(window, 6 * TARGET_RATE)
    overlap = int(0.05 * TARGET_RATE)
    step = TARGET_RATE - overlap
    seams = np.concatenate([tiled[slice(k * step, k * step + overlap)] for k in range(1, 5)])
    assert abs(10 * np.log10(np.mean(seams**2) / np.mean(window**2))) < 0.5


def test_crossfade_removes_the_seam_step():
    """A window whose ends differ leaves a step at a butt join and none through the fade."""
    ramp = np.linspace(-1.0, 1.0, TARGET_RATE).astype(np.float32)
    butt = np.max(np.abs(np.diff(tile_noise(ramp, 2 * TARGET_RATE))))
    set_tile_crossfade(0.02)
    faded = np.max(np.abs(np.diff(tile_noise(ramp, 2 * TARGET_RATE))))
    assert butt > 1.9
    assert faded < 0.01


def test_overlap_too_long_falls_back_to_the_butt_join(window):
    """A fade of half the window or more cannot be laid, so the window is butt-joined."""
    set_tile_crossfade(0.6)
    np.testing.assert_array_equal(tile_noise(window, 2 * TARGET_RATE), np.tile(window, 2))


def test_negative_seconds_clamp_to_off(window):
    """A negative fade is off."""
    set_tile_crossfade(-1.0)
    np.testing.assert_array_equal(tile_noise(window, 2 * TARGET_RATE), np.tile(window, 2))


def test_inject_tape_noise_keeps_its_margin_with_the_fade(window):
    """The injected noise sits at the requested margin under the programme either way."""
    set_tile_crossfade(0.02)
    programme = np.random.default_rng(5).normal(0.0, 0.3, 3 * TARGET_RATE).astype(np.float32)
    noisy = inject_tape_noise(programme, window, 20.0, rng=np.random.default_rng(1))
    margin = 10 * np.log10(np.mean(programme**2) / np.mean((noisy - programme) ** 2))
    assert abs(margin - 20.0) < 0.01
