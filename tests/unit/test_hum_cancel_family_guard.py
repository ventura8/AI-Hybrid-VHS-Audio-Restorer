"""The hum canceller's family guard: a scanner notch waives the missing fundamental only for its own family."""

from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from modules import hum_cancel

RATE = 44100
SECONDS = 8.0


def _time():
    return np.arange(int(RATE * SECONDS)) / RATE


def _series(f0, harmonics, level=0.05):
    t = _time()
    return sum(level * np.cos(2 * np.pi * f0 * k * t) for k in harmonics)


def _hiss(seed=2, level=0.01):
    return np.random.default_rng(seed).normal(0.0, level, int(RATE * SECONDS))


def _write(path, channels):
    sf.write(str(path), np.stack(channels, axis=1).astype(np.float32), RATE, subtype="FLOAT")
    return path


@pytest.fixture(name="humming")
def humming_fixture(tmp_path):
    """Genuine 50.3 Hz hum, fundamental included, over hiss."""
    hum = _series(50.3, range(1, 9)) + _hiss()
    return _write(tmp_path / "humming.wav", [hum, hum])


def _sixty_partials_over_fifty_hum(tmp_path):
    """A 50 Hz notch upstream has left real 50 Hz hum's upper lines and a 60 Hz programme series at h3-h6."""
    signal = _series(60.0, [3, 4, 5, 6], level=0.08) + _hiss()
    return _write(tmp_path / "partials.wav", [signal, signal])


def test_the_family_guard_refuses_a_series_the_scanner_did_not_notch(tmp_path):
    """With the guard on, a 50 Hz notch does not excuse a 60 Hz series its missing fundamental."""
    source = _sixty_partials_over_fifty_hum(tmp_path)
    strategy = {"profile": {"notch_hz": 50.0}}
    with (
        patch.object(hum_cancel, "detect_mains_hz", return_value=60.0),
        patch.object(hum_cancel, "HUM_CANCEL_FAMILY_GUARD", True),
        patch("modules.hum_cancel.log_msg") as log,
    ):
        assert hum_cancel.apply_when_needed(source, tmp_path, strategy=strategy) == source
    assert "no line at the fundamental" in log.call_args[0][0]


def test_the_family_guard_off_keeps_the_waiver_for_any_notch(tmp_path):
    """Off, the guard leaves today's behaviour: any notch waives the fundamental and the series is cancelled."""
    source = _sixty_partials_over_fifty_hum(tmp_path)
    strategy = {"profile": {"notch_hz": 50.0}}
    with (
        patch.object(hum_cancel, "detect_mains_hz", return_value=60.0),
        patch.object(hum_cancel, "HUM_CANCEL_FAMILY_GUARD", False),
        patch("modules.hum_cancel.log_msg") as log,
    ):
        produced = hum_cancel.apply_when_needed(source, tmp_path, strategy=strategy)
    assert produced != source
    assert "Cancelled" in log.call_args[0][0]


def test_the_family_guard_keeps_genuine_hum_of_the_notched_family(humming, tmp_path):
    """On, real 50 Hz hum under a 50 Hz notch is still cancelled, and a missing fundamental is still waived."""
    source = humming
    strategy = {"profile": {"notch_hz": 50.0}}
    with patch.object(hum_cancel, "HUM_CANCEL_FAMILY_GUARD", True), patch("modules.hum_cancel.log_msg") as log:
        produced = hum_cancel.apply_when_needed(source, tmp_path, strategy=strategy)
    assert produced != source
    assert "Cancelled" in log.call_args[0][0]
    voice = _series(50.0, [2, 4, 6, 8], level=0.08) + _hiss()
    upper = _write(tmp_path / "upper.wav", [voice, voice])
    with patch.object(hum_cancel, "HUM_CANCEL_FAMILY_GUARD", True), patch("modules.hum_cancel.log_msg") as log:
        assert hum_cancel.apply_when_needed(upper, tmp_path / "w2", strategy=strategy) != upper
    assert "Cancelled" in log.call_args[0][0]


def test_the_family_guard_matches_within_a_hertz():
    """The notch counts for a fundamental within a hertz of it, the skip follows the match, and no notch never counts."""
    strategy = {"profile": {"notch_hz": 50.0}}
    with patch.object(hum_cancel, "HUM_CANCEL_FAMILY_GUARD", True), patch.object(hum_cancel, "APL_HUM_SKIP_NOTCHED", True):
        assert hum_cancel._same_family(50.4, strategy)
        assert not hum_cancel._same_family(60.0, strategy)
        assert not hum_cancel._same_family(50.0, {})
    with patch.object(hum_cancel, "HUM_CANCEL_FAMILY_GUARD", False):
        assert hum_cancel._same_family(60.0, strategy)


def test_the_skip_and_the_waiver_follow_the_match():
    """A match skips the notched harmonics and waives the fundamental; a mismatch does neither; a direct call keeps its own."""
    strategy = {"profile": {"notch_hz": 50.0}}
    with patch.object(hum_cancel, "HUM_CANCEL_FAMILY_GUARD", True), patch.object(hum_cancel, "APL_HUM_SKIP_NOTCHED", True):
        assert hum_cancel._upstream(50.0, strategy, (), False) == ((1, 2), True)
        assert hum_cancel._upstream(60.0, strategy, (), False) == ((), False)
        assert hum_cancel._upstream(60.0, hum_cancel._NO_REPORT, (3,), True) == ((3,), True)


@pytest.mark.parametrize(("notch", "f0"), [(100.0, 50.0), (120.0, 60.0)])
def test_a_notch_voted_at_the_second_harmonic_names_its_family(notch, f0):
    """A 100 or 120 Hz scanner vote is the 50 or 60 Hz family, as the pre-conditioning notches it."""
    strategy = {"profile": {"notch_hz": notch}}
    with patch.object(hum_cancel, "HUM_CANCEL_FAMILY_GUARD", True), patch.object(hum_cancel, "APL_HUM_SKIP_NOTCHED", True):
        assert hum_cancel._same_family(f0, strategy)
        assert not hum_cancel._same_family(110.0 - f0, strategy)
        assert hum_cancel._upstream(f0, strategy, (), False) == ((1, 2), True)
