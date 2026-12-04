"""The ear's audible-hum reading (`modules/ear/hum_line.py`): a steady mains line over ISO 226 at the critical level."""

import numpy as np
import pytest

from modules.ear import hiss_floor, hum_line
from scripts.restoration_quality import gates as g
from scripts.restoration_quality import scorecard

RATE = 8000


def _programme(seconds, line_hz=None, line_db=-30.0, seed=0):
    """Bursts of loud noise (the loud frames) over a quiet bed, with an optional steady hum `line_db` dBFS peak at
    `line_hz` and its second harmonic 20 dB under it (a family needs two held harmonics)."""
    rng = np.random.default_rng(seed)
    count = seconds * RATE
    t = np.arange(count) / RATE
    gate = (np.floor(t / 2.0) % 2 == 0).astype(float)
    signal = 0.3 * rng.standard_normal(count) * gate + 1e-4 * rng.standard_normal(count)
    if line_hz:
        signal = signal + 10.0 ** (line_db / 20.0) * (np.sin(2 * np.pi * line_hz * t) + 0.1 * np.sin(4 * np.pi * line_hz * t))
    return signal


def _tone(seconds, freq, level_db):
    """A steady sine `level_db` dBFS peak."""
    return 10.0 ** (level_db / 20.0) * np.sin(2 * np.pi * freq * np.arange(seconds * RATE) / RATE)


def test_iso226_reads_the_table_and_interpolates_on_log_frequency():
    """ISO 226 at a table point, between two, and clamped above 250 Hz."""
    assert hum_line.iso226_threshold_db(50.0) == pytest.approx(44.0)
    assert 22.1 < hum_line.iso226_threshold_db(110.0) < 26.5
    assert hum_line.iso226_threshold_db(1000.0) == pytest.approx(11.4)


def test_a_loud_steady_line_is_audible_and_measured_off_grid():
    """A steady 50.6 Hz line clears ISO 226 and is read at its measured frequency."""
    lines = hum_line.side_lines(_programme(40, 50.6, -30.0), RATE)
    margin, line_hz = hum_line.side_margin(lines)
    assert margin > 5.0
    assert line_hz == pytest.approx(50.6, abs=0.5)


def test_a_quiet_line_or_none_reads_under_the_threshold():
    """A line far under ISO 226, or no line at all, reads a negative margin."""
    quiet, _ = hum_line.side_margin(hum_line.side_lines(_programme(40, 50.0, -95.0), RATE))
    clean, _ = hum_line.side_margin(hum_line.side_lines(_programme(40), RATE))
    assert quiet < 0.0
    assert clean < 0.0


def test_silent_or_short_sides_read_nothing():
    """Digital silence and a side shorter than one stretch read no line."""
    assert not hum_line.side_lines(np.zeros(RATE * 10), RATE)
    assert not hum_line.side_lines(_programme(1), RATE)
    assert hum_line.side_margin({}) == (None, None)


def test_the_entries_pair_source_and_output_one_sided():
    """The file entries carry both sides, the delta and the one-sided excess."""
    entries = hum_line.hum_entries(_programme(30, 60.0, -30.0), _programme(30, seed=1), RATE)
    margin = entries["dsp.hum_line_margin_db"]
    assert margin["source"] > 0.0 > margin["output"]
    assert margin["delta"] == pytest.approx(margin["output"] - margin["source"])
    excess = entries["dsp.hum_line_excess_db"]
    assert excess["output"] == 0.0 and excess["source"] == pytest.approx(margin["source"])
    assert entries["meta.hum_line_hz"]["source"] == pytest.approx(60.0, abs=0.5)


def test_a_silent_side_leaves_the_delta_empty():
    """A side with no reading leaves its value and the delta None."""
    entries = hum_line.hum_entries(_programme(30, 50.0, -30.0), np.zeros(RATE * 30), RATE)
    assert entries["dsp.hum_line_margin_db"]["output"] is None
    assert entries["dsp.hum_line_margin_db"]["delta"] is None


def test_the_level_follows_the_critical_playback_level(monkeypatch):
    """Raising the critical level raises every margin by as much."""
    signal = _programme(30, 50.0, -30.0)
    base, _ = hum_line.side_margin(hum_line.side_lines(signal, RATE))
    monkeypatch.setattr(hiss_floor, "L_CRIT_DB", hiss_floor.L_CRIT_DB + 10.0)
    raised, _ = hum_line.side_margin(hum_line.side_lines(signal, RATE))
    assert raised - base == pytest.approx(10.0, abs=0.01)


def test_the_flag_is_reported_only_and_in_no_grid():
    """`listener.hum` is soft, the reading is registered, and no v4 grid reads it."""
    gate = g.GATES["listener.hum"]
    assert (gate.metric, gate.op, gate.threshold, gate.severity) == ("dsp.hum_line_margin_db", "<=", 0.0, g.SOFT)
    assert "dsp.hum_line_excess_db" in scorecard.METRICS
    for grid in ("tata_v4.yaml", "music_v4.yaml"):
        text = (hum_line.__file__.rsplit("modules", 1)[0] + "scripts/tune_grids/" + grid).replace("\\", "/")
        with open(text, encoding="utf-8") as handle:
            assert "hum_line" not in handle.read()


def test_harmonics_follow_the_measured_fundamental_and_skip_partials_off_it():
    """Lines at 2 and 4 * 50.5 Hz set f0' from h2; a steady 236 Hz partial off 4 * f0' reads no h4 line."""
    signal = _programme(40) + _tone(40, 101.0, -30.0) + _tone(40, 202.0, -36.0) + _tone(40, 236.0, -30.0)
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
    lines = hum_line.side_lines(_programme(40), RATE)
    assert min(margin for margin, _ in lines.values()) == hum_line.MARGIN_FLOOR_DB


def test_f0_follows_the_most_voted_peak_and_falls_back_to_the_nominal():
    """The fundamental is the peak most stretches hold; with no held peak, the nominal."""
    spectra = hum_line.quiet_spectra(_programme(40, 49.0, -30.0), RATE)
    assert hum_line.family_f0_hz(spectra, 50.0) == pytest.approx(49.0, abs=0.3)
    flat = hum_line.Spectra(spectra.freqs, np.ones_like(spectra.power))
    assert hum_line.family_f0_hz(flat, 50.0) is None


def test_a_voted_f0_without_two_harmonics_falls_back_to_the_nominal_family():
    """A lone held 49 Hz peak wins the vote but holds no second harmonic; nominal 150 and 200 Hz lines confirm 50 Hz."""
    signal = _programme(40) + _tone(40, 49.0, -30.0) + _tone(40, 150.0, -40.0) + _tone(40, 200.0, -40.0)
    spectra = hum_line.quiet_spectra(signal, RATE)
    assert hum_line.voted_f0_hz(spectra, 50.0) == pytest.approx(49.0, abs=0.3)
    assert hum_line.family_f0_hz(spectra, 50.0) == 50.0


def test_a_lone_line_off_the_mains_ratios_reads_no_hum():
    """One steady 54 Hz line with no harmonic beside it (8 % off 50 Hz, at no PAL ratio) confirms no family."""
    lines = hum_line.side_lines(_programme(40) + _tone(40, 54.0, -30.0), RATE)
    assert max(margin for margin, _ in lines.values()) == hum_line.MARGIN_FLOOR_DB


def test_a_lone_steady_mains_line_reads_hum():
    """One steady line alone confirms its family at a mains ratio: 50 Hz h1 (mtv), and 125 Hz, h2 of 62.5 Hz."""
    margin, line_hz = hum_line.side_margin(hum_line.side_lines(_programme(40) + _tone(40, 50.0, -30.0), RATE))
    assert margin > 0.0 and line_hz == pytest.approx(50.0, abs=0.5)
    lines = hum_line.side_lines(_programme(40) + _tone(40, 125.0, -30.0), RATE)
    assert lines[120.0][0] > 0.0 and lines[120.0][1] == pytest.approx(125.0, abs=0.5)


def test_the_mains_ratios_hold_within_half_a_percent():
    """50, 60 and their 25/24 and 24/25 speed-ups pass; 57.125 Hz (0.8 % off 57.6) and 54 Hz do not."""
    for f0 in (50.0, 60.0, 62.5, 52.1, 57.6, 48.0, 62.7):
        assert hum_line.mains_ratio(f0)
    for f0 in (57.125, 54.0, 51.75):
        assert not hum_line.mains_ratio(f0)


def test_the_single_line_needs_half_the_stretches_and_no_level_slack():
    """A line held in under half the stretches, or one whose level varies more than its ring's, confirms nothing."""
    spectra = hum_line.quiet_spectra(_programme(40) + _tone(40, 50.0, -30.0), RATE)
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
    spectra = hum_line.quiet_spectra(_programme(40, 50.0, -30.0), RATE)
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
    entries = hum_line.hum_entries(_programme(20, 50.0, -30.0), _programme(60, 50.0, -30.0), RATE)
    assert entries["meta.hum_line_coarse"] == {"source": 1.0, "output": 0.0}
    assert hum_line.side_reading(np.zeros(RATE * 10), RATE) == ({}, False)


def _whine(seconds, rates_db, rate=44100, seed=1):
    """Hiss with steady video line whines {Hz: dBFS peak} at a 44.1 kHz rate."""
    rng = np.random.default_rng(seed)
    t = np.arange(seconds * rate) / rate
    signal = 1e-3 * rng.standard_normal(len(t))
    for freq, level_db in rates_db.items():
        signal = signal + 10.0 ** (level_db / 20.0) * np.sin(2 * np.pi * freq * t)
    return signal


@pytest.mark.parametrize(
    ("whines", "standard"),
    [({15625.0: -30.0}, 50.0), ({15734.26: -30.0}, 60.0), ({15625.0: -30.0, 15734.26: -33.0}, None), ({}, None)],
)
def test_the_whine_names_the_standard_only_when_it_stands_over_the_other_rate(whines, standard):
    """A lone 15625 Hz whine is PAL, a 15734 Hz one NTSC; both within 6 dB, or hiss alone, name none."""
    assert hum_line.whine_standard(_whine(4, whines), 44100) == standard


def test_a_rate_under_the_band_names_no_standard():
    """At 8 kHz the band lies over Nyquist: no whine."""
    assert hum_line.whine_standard(_programme(10), RATE) is None


def test_the_rate_level_is_minus_infinity_off_the_spectrum():
    """No bin within +-6 Hz of the rate reads -inf."""
    assert hum_line._rate_level_db(np.zeros(2), np.array([0.0, 100.0]), 15625.0) == -np.inf


@pytest.mark.parametrize(("f0", "standard"), [(50.4, 50.0), (59.2, 60.0), (62.5, None), (48.0, None)])
def test_a_fundamental_maps_to_a_standard_within_a_hertz(f0, standard):
    """Within +-1 Hz of 50 is PAL, of 60 NTSC; the PAL speed-ups stay unmapped."""
    assert hum_line.f0_standard(f0) == standard


@pytest.mark.parametrize(
    ("f0", "standard", "slack"),
    [
        (60.0, 50.0, None),
        (50.0, 50.0, hum_line.LEVEL_SLACK_DB),
        (62.5, 50.0, hum_line.SINGLE_SLACK_DB),
        (50.0, None, hum_line.SINGLE_SLACK_DB),
    ],
)
def test_the_whine_refuses_the_other_standard_and_widens_the_same_one(f0, standard, slack):
    """W: 60 Hz under a PAL whine is refused; S: 50 Hz takes `LEVEL_SLACK_DB`; the PAL speed-ups and no whine keep 0."""
    assert hum_line.single_slack_db(f0, standard) == slack


@pytest.mark.parametrize(("standard", "f0"), [(None, 60.0), (60.0, 60.0), (50.0, None)])
def test_the_single_path_follows_the_whine(standard, f0):
    """A lone 60 Hz line reads under no whine or an NTSC one and not under a PAL one."""
    spectra = hum_line.quiet_spectra(_programme(40) + _tone(40, 60.0, -30.0), RATE)
    assert hum_line.family_f0_hz(spectra, 60.0, standard) == f0


def test_the_same_standard_gives_the_single_path_the_level_slack():
    """A line steady only within 1.5 dB of its ring confirms under the same standard's whine alone; 54 Hz never."""
    quiet = hum_line.quiet_spectra(1e-4 * np.random.default_rng(0).standard_normal(40 * RATE) + _tone(40, 60.0, -30.0), RATE)
    near = np.flatnonzero(np.abs(quiet.freqs - 60.0) <= 1.0)
    wobbly = quiet.power.copy()
    wobbly[::2, near] *= 10.0 ** ((hum_line.LEVEL_SLACK_DB + 2.0) / 10.0)
    loose = hum_line.Spectra(quiet.freqs, wobbly)
    assert not hum_line._single_mains_line(loose, 60.0)
    assert hum_line._single_mains_line(loose, 60.0, 60.0)


def test_a_side_reads_its_own_whine(monkeypatch):
    """`side_reading` hands the side's whine to the single path."""
    seen = []
    monkeypatch.setattr(hum_line, "whine_standard", lambda mono, rate: 50.0)
    monkeypatch.setattr(hum_line, "_fundamentals", lambda spectra, standard=None: seen.append(standard) or [])
    hum_line.side_reading(_programme(20), RATE)
    assert seen == [50.0]


def test_a_line_off_the_rates_names_no_standard():
    """The scan names the nearer rate of any line in its band; a 15826 Hz tone (284-out) is no whine."""
    assert hum_line.whine_standard(_whine(4, {15826.0: -30.0}), 44100) is None
