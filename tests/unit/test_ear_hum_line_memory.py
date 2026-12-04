"""Memory-bounded `modules/ear/hum_line.py` (2026-12-05): the sorted vote, the blockwise quiet spectra and level,
one averaged whine spectrum, and digitally silent stretches left out of the quiet quantile."""

import numpy as np
import pytest

from modules.ear import hum_line
from tests.unit.test_ear_hum_line import RATE, _programme


def _matrix_votes(candidates, tolerance):
    """The n x n difference matrix `voted_f0_hz` used before 2026-12-05 (the reference for `vote_counts`)."""
    return np.sum(np.abs(candidates[:, np.newaxis] - candidates[np.newaxis, :]) <= tolerance[:, np.newaxis], axis=1)


@pytest.mark.parametrize("seed", range(20))
def test_the_sorted_vote_counts_equal_the_difference_matrix(seed):
    """Random candidates near 50 Hz, with repeats and values exactly a tolerance apart, count the same votes."""
    rng = np.random.default_rng(seed)
    count = int(rng.integers(1, 400))
    base = rng.uniform(47.5, 52.5, count)
    grid = 50.0 + 0.25 * rng.integers(-8, 8, count)
    candidates = np.where(rng.random(count) < 0.3, grid, base)
    candidates[rng.integers(0, count, count // 4)] = candidates[0]
    tolerance = np.maximum(hum_line.READ_REL * candidates, hum_line.F0_VOTE_HZ)
    assert np.array_equal(hum_line.vote_counts(candidates, tolerance), _matrix_votes(candidates, tolerance))


def test_a_single_candidate_votes_for_itself():
    """One candidate holds its own vote."""
    assert hum_line.vote_counts(np.array([50.0]), np.array([0.25])).tolist() == [1]


def _whole_quiet_power(mono):
    """The whole-array quiet spectra `quiet_spectra` computed before 2026-12-05 (no silence filter)."""
    low = hum_line.scipy.signal.resample_poly(np.asarray(mono, dtype=np.float64), hum_line.READ_RATE, RATE)
    window = np.hanning(hum_line.STRETCH)
    stretches = np.lib.stride_tricks.sliding_window_view(low, hum_line.STRETCH)[:: hum_line.HOP]
    power = 2.0 / (hum_line.STRETCH * np.sum(window**2)) * np.abs(np.fft.rfft(stretches * window, axis=1)) ** 2
    level = np.mean(stretches**2, axis=1)
    return power[level <= np.quantile(level, hum_line.QUIET_FRACTION)]


def test_the_blockwise_quiet_spectra_equal_the_whole_array_ones(monkeypatch):
    """Blocks of 3 stretches give bit for bit the spectra of the whole array, float32 input included."""
    mono = _programme(60, 50.0)
    reference = _whole_quiet_power(mono)
    monkeypatch.setattr(hum_line, "BLOCK_STRETCHES", 3)
    assert np.array_equal(hum_line.quiet_spectra(mono, RATE).power, reference)
    single = mono.astype(np.float32)
    assert np.array_equal(hum_line.quiet_spectra(single, RATE).power, _whole_quiet_power(single))


def test_a_float32_side_reads_as_its_float64_copy(monkeypatch):
    """The side is no longer copied to float64: a float32 side reads bit for bit what its float64 copy reads."""
    monkeypatch.setattr(hum_line, "BLOCK_STRETCHES", 4)
    single = _programme(60, 50.0).astype(np.float32)
    assert hum_line.side_reading(single, RATE) == hum_line.side_reading(single.astype(np.float64), RATE)


def test_digitally_silent_stretches_are_left_out_of_the_quiet_quantile():
    """A mute (or the leader) never takes a quiet slot; a side of mutes alone reads no stretch."""
    level = np.array([0.0, 1e-12, 1e-4, 2e-4, 3e-4, 4e-4, 1e-2, 1e-2, 1e-2, 1e-2])
    assert hum_line.quiet_rows(level).tolist() == [2, 3, 4]
    assert hum_line.quiet_rows(np.zeros(5)).size == 0


def test_a_muted_head_keeps_the_hum_reading():
    """A third of the side digitally muted leaves the line's reading where the unmuted programme puts it."""
    mono = _programme(60, 50.0)
    muted = np.concatenate([np.zeros(30 * RATE), mono])
    assert hum_line.side_margin(hum_line.side_lines(muted, RATE))[1] == pytest.approx(50.0, abs=0.5)
    # Only the stretch that ends where the programme starts (its edge under the Hann taper) reads near silence.
    assert np.sum(np.sum(hum_line.quiet_spectra(muted, RATE).power, axis=1) < 1e-12) <= 1


def test_an_all_silent_read_reads_no_spectra(monkeypatch):
    """When every stretch is under the silence level the side reads no spectra."""
    monkeypatch.setattr(hum_line, "quiet_rows", lambda level: np.array([], dtype=np.int64))
    assert hum_line.quiet_spectra(_programme(10), RATE) is None


def test_the_whine_reads_the_averaged_spectrum_once(monkeypatch):
    """`whine_standard` computes `crt_line.averaged_power` once for the search and the level comparison."""
    calls = []
    real = hum_line.crt_line.averaged_power
    monkeypatch.setattr(hum_line.crt_line, "averaged_power", lambda mono: calls.append(1) or real(mono))
    hum_line.whine_standard(_programme(10), 44100)
    assert len(calls) == 1


def test_the_blockwise_level_reads_silence_and_sound(monkeypatch):
    """The side's level is summed a block at a time and still tells silence from sound."""
    monkeypatch.setattr(hum_line, "BLOCK_STRETCHES", 1)
    assert hum_line.side_lines(_programme(10), RATE)
    assert not hum_line.side_lines(np.zeros(10 * RATE), RATE)
