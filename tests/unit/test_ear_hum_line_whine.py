"""The hum reading's video line whine and the standard it names (`modules/ear/hum_line.py`)."""

import numpy as np
import pytest

from modules.ear import hum_line
from tests.unit.hum_line_audio import RATE, programme, tone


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
    assert hum_line.whine_standard(programme(10), RATE) is None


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
    spectra = hum_line.quiet_spectra(programme(40) + tone(40, 60.0, -30.0), RATE)
    assert hum_line.family_f0_hz(spectra, 60.0, standard) == f0


def test_the_same_standard_gives_the_single_path_the_level_slack():
    """A line steady only within 1.5 dB of its ring confirms under the same standard's whine alone; 54 Hz never."""
    quiet = hum_line.quiet_spectra(1e-4 * np.random.default_rng(0).standard_normal(40 * RATE) + tone(40, 60.0, -30.0), RATE)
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
    hum_line.side_reading(programme(20), RATE)
    assert seen == [50.0]


def test_a_line_off_the_rates_names_no_standard():
    """The scan names the nearer rate of any line in its band; a 15826 Hz tone (284-out) is no whine."""
    assert hum_line.whine_standard(_whine(4, {15826.0: -30.0}), 44100) is None
