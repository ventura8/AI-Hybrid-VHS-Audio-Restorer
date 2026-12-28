"""The hum reading's fundamental vote, mains ratios and steadiness (`modules/ear/hum_line.py`)."""

import numpy as np
import pytest

from modules.ear import hum_line
from tests.unit.hum_line_audio import RATE, programme, tone


def test_harmonics_follow_the_measured_fundamental_and_skip_partials_off_it():
    """Lines at 2 and 4 * 50.5 Hz set f0' from h2; a steady 236 Hz partial off 4 * f0' reads no h4 line."""
    signal = programme(40) + tone(40, 101.0, -30.0) + tone(40, 202.0, -36.0) + tone(40, 236.0, -30.0)
    lines = hum_line.side_lines(signal, RATE)
    assert lines[100.0][1] == pytest.approx(101.0, abs=0.5)
    assert lines[100.0][0] > 0.0
    assert lines[240.0][0] < 0.0 < lines[200.0][0]


def test_a_line_held_in_fewer_stretches_ramps_down_instead_of_dropping():
    """Held in every stretch it reads its median; in a third, 10 log10 of the ramp's weight under it; in a fifth, none."""
    power = np.full(10, 4.0)
    held = np.ones(10)
    assert hum_line.steady_power(power, held) == pytest.approx(4.0)
    third = np.array([1.0] * 4 + [0.0] * 6)
    assert hum_line.steady_power(power, third) == pytest.approx(4.0 * (0.4 - 0.25) / 0.25)
    assert hum_line.steady_power(power, np.array([1.0] * 2 + [0.0] * 8)) == 0.0


def test_the_weighted_median_follows_the_weights():
    """A heavy weight pulls the median to its value."""
    assert hum_line.weighted_median(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 1.0])) == 2.0
    assert hum_line.weighted_median(np.array([1.0, 2.0, 3.0]), np.array([0.1, 0.1, 5.0])) == 3.0


def test_no_line_reads_the_floor_not_minus_110():
    """A side with no line reads `MARGIN_FLOOR_DB` on every harmonic."""
    lines = hum_line.side_lines(programme(40), RATE)
    assert min(margin for margin, _ in lines.values()) == hum_line.MARGIN_FLOOR_DB


def test_f0_follows_the_most_voted_peak_and_falls_back_to_the_nominal():
    """The fundamental is the peak most stretches hold; with no held peak, the nominal."""
    spectra = hum_line.quiet_spectra(programme(40, 49.0, -30.0), RATE)
    assert hum_line.family_f0_hz(spectra, 50.0) == pytest.approx(49.0, abs=0.3)
    flat = hum_line.Spectra(spectra.freqs, np.ones_like(spectra.power))
    assert hum_line.family_f0_hz(flat, 50.0) is None


def test_a_voted_f0_without_two_harmonics_falls_back_to_the_nominal_family():
    """A lone held 49 Hz peak wins the vote but holds no second harmonic; nominal 150 and 200 Hz lines confirm 50 Hz."""
    signal = programme(40) + tone(40, 49.0, -30.0) + tone(40, 150.0, -40.0) + tone(40, 200.0, -40.0)
    spectra = hum_line.quiet_spectra(signal, RATE)
    assert hum_line.voted_f0_hz(spectra, 50.0) == pytest.approx(49.0, abs=0.3)
    assert hum_line.family_f0_hz(spectra, 50.0) == 50.0


def test_a_lone_line_off_the_mains_ratios_reads_no_hum():
    """One steady 54 Hz line with no harmonic beside it (8 % off 50 Hz, at no PAL ratio) confirms no family."""
    lines = hum_line.side_lines(programme(40) + tone(40, 54.0, -30.0), RATE)
    assert max(margin for margin, _ in lines.values()) == hum_line.MARGIN_FLOOR_DB


def test_a_lone_steady_mains_line_reads_hum():
    """One steady line alone confirms its family at a mains ratio: 50 Hz h1 (mtv), and 125 Hz, h2 of 62.5 Hz."""
    margin, line_hz = hum_line.side_margin(hum_line.side_lines(programme(40) + tone(40, 50.0, -30.0), RATE))
    assert margin > 0.0
    assert line_hz == pytest.approx(50.0, abs=0.5)
    lines = hum_line.side_lines(programme(40) + tone(40, 125.0, -30.0), RATE)
    assert lines[120.0][0] > 0.0
    assert lines[120.0][1] == pytest.approx(125.0, abs=0.5)


def test_the_mains_ratios_hold_within_half_a_percent():
    """50, 60 and their 25/24 and 24/25 speed-ups pass; 57.125 Hz (0.8 % off 57.6) and 54 Hz do not."""
    for f0 in (50.0, 60.0, 62.5, 52.1, 57.6, 48.0, 62.7):
        assert hum_line.mains_ratio(f0)
    for f0 in (57.125, 54.0, 51.75):
        assert not hum_line.mains_ratio(f0)


def test_the_single_line_needs_half_the_stretches_and_no_level_slack():
    """A line held in under half the stretches, or one whose level varies more than its ring's, confirms nothing."""
    spectra = hum_line.quiet_spectra(programme(40) + tone(40, 50.0, -30.0), RATE)
    assert hum_line.single_line(spectra, 50.0)
    assert not hum_line.single_line(hum_line.Spectra(spectra.freqs, np.ones_like(spectra.power)), 50.0)
    sparse = spectra.power.copy()
    near = np.flatnonzero(np.abs(spectra.freqs - 50.0) <= 1.0)
    third = len(sparse) // 3
    sparse[third:, near] = 0.0
    assert not hum_line.single_line(hum_line.Spectra(spectra.freqs, sparse), 50.0)
    wobbly = spectra.power.copy()
    wobbly[::2, near] *= 1e8
    assert not hum_line.single_line(hum_line.Spectra(spectra.freqs, wobbly), 50.0)


def test_the_coarse_slack_widens_only_on_coarse_high_harmonics():
    """Under ten quiet stretches h3/h4 (from 140 Hz) take `COARSE_LEVEL_SLACK_DB`; h1/h2, or a long side, the base."""
    coarse = hum_line.Spectra(np.zeros(3), np.ones((5, 3)))
    long_side = hum_line.Spectra(np.zeros(3), np.ones((20, 3)))
    assert hum_line.level_slack_db(coarse, 180.0) == hum_line.COARSE_LEVEL_SLACK_DB
    assert hum_line.level_slack_db(coarse, 120.0) == hum_line.LEVEL_SLACK_DB
    assert hum_line.level_slack_db(long_side, 180.0) == hum_line.LEVEL_SLACK_DB


def test_a_vote_from_a_few_stretches_falls_back_to_the_nominal():
    """A voted f0' held in under a quarter of the stretches is refused; the nominal family is checked instead."""
    spectra = hum_line.quiet_spectra(programme(40, 50.0, -30.0), RATE)
    power = spectra.power.copy()
    rows = len(power)
    near = np.flatnonzero(np.abs(spectra.freqs - 49.0) < 0.1)
    power[: max(1, rows // 5), near] *= 1e6
    biased = hum_line.Spectra(spectra.freqs, power)
    assert hum_line.voted_f0_hz(biased, 50.0) == pytest.approx(50.0, abs=0.3)
    sparse = hum_line.Spectra(spectra.freqs, np.ones_like(power))
    sparse.power[: max(1, rows // 5), near] = 1e6
    assert hum_line.voted_f0_hz(sparse, 50.0) is None


def test_a_wandering_or_level_following_partial_is_not_steady():
    """Peaks that move more than a bin, or a level that varies far more than its ring, read as programme."""
    freqs = np.array([100.0, 100.0, 100.0])
    ring = np.ones(3)
    assert hum_line.is_steady(freqs, np.full(3, 10.0), ring, 100.0)
    assert not hum_line.is_steady(np.array([99.0, 100.0, 101.0]), np.full(3, 10.0), ring, 100.0)
    assert not hum_line.is_steady(freqs, np.array([1.0, 100.0, 10000.0]), ring, 100.0)
    assert not hum_line.is_steady(freqs[:1], np.full(1, 10.0), ring[:1], 100.0)


def test_the_level_slack_is_an_argument():
    """A level std of 4.7 dB over a flat ring fails with no slack and passes with 5 dB."""
    freqs, ring, level = np.full(3, 100.0), np.ones(3), np.array([10.0, 100.0, 10.0])
    assert not hum_line.is_steady(freqs, level, ring, 100.0, 0.0)
    assert hum_line.is_steady(freqs, level, ring, 100.0, 5.0)


def test_short_sides_are_flagged_coarse():
    """Under ten quiet stretches the entries flag the side coarse; a longer side is not."""
    entries = hum_line.hum_entries(programme(20, 50.0, -30.0), programme(60, 50.0, -30.0), RATE)
    assert entries["meta.hum_line_coarse"] == {"source": 1.0, "output": 0.0}
    assert hum_line.side_reading(np.zeros(RATE * 10), RATE) == ({}, False)
