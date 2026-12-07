"""The hum canceller's own evidence (`apl_hum_own_evidence`): off keeps the plan, on re-reads two refusals."""

from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from modules import hum_cancel, hum_evidence

RATE = 16000
SECONDS = 140.0


def _time():
    return np.arange(int(RATE * SECONDS)) / RATE


def _hiss(seed=3, level=0.01):
    return np.random.default_rng(seed).normal(0.0, level, int(RATE * SECONDS))


def _write(path, signal):
    sf.write(str(path), np.stack([signal, signal], axis=1).astype(np.float32), RATE, subtype="FLOAT")
    return path


@pytest.fixture(name="speed_shifted")
def speed_shifted_fixture(tmp_path):
    """Hum played back 2.3% fast, at 51.15 Hz, with no fundamental (h2-h6), over hiss."""
    t = _time()
    hum = sum(0.03 * np.cos(2 * np.pi * 51.15 * k * t + k) for k in range(2, 7))
    return _write(tmp_path / "shifted.wav", hum + _hiss())


def _plan(source, on):
    """(plan, reason) as `apply_when_needed` decides them, its cancellation stubbed."""
    with (
        patch.object(hum_cancel, "detect_mains_hz", return_value=50.0),
        patch.object(hum_cancel, "APL_HUM_OWN_EVIDENCE", on),
        patch.object(hum_cancel, "cancel_mains", return_value="done") as cancel,
        patch("modules.hum_cancel.log_msg") as log,
    ):
        hum_cancel.apply_when_needed(source, source.parent)
    if cancel.called:
        return cancel.call_args[0][2:], None
    return None, log.call_args[0][0].split("Skipped: ")[1].rstrip(".")


def test_off_keeps_the_refusal(speed_shifted):
    """Off, the series is refused as before (the bytes the shipped plan gives)."""
    plan, reason = _plan(speed_shifted, False)
    assert plan is None
    assert reason in hum_cancel.OWN_EVIDENCE_REFUSALS


def test_on_cancels_held_hum_at_the_decks_speed(speed_shifted):
    """On, the fundamental-less series is found at 51.15 Hz and kept."""
    plan, reason = _plan(speed_shifted, True)
    assert reason is None
    refined, gated = plan
    assert abs(refined - 51.15) < 0.1
    assert {harmonic for harmonic, _line, _floor in gated} >= {2, 3, 4}


def test_on_refuses_a_hiss_only_file(tmp_path):
    """On, a file with nothing but hiss stays refused."""
    source = _write(tmp_path / "hiss.wav", _hiss(5))
    with patch.object(hum_cancel, "refine_f0", return_value=None):
        plan, reason = _plan(source, True)
    assert plan is None
    assert reason in hum_cancel.OWN_EVIDENCE_REFUSALS


def test_off_is_identical_whatever_the_evidence(speed_shifted):
    """Off never calls the own-evidence reader."""
    with patch.object(hum_cancel, "own_evidence_series", side_effect=AssertionError):
        assert _plan(speed_shifted, False)[0] is None


def test_stretch_starts():
    """Stretches spread evenly, one when only one fits."""
    assert hum_evidence.stretch_starts(10, 20) == [0]
    assert hum_evidence.stretch_starts(130, 10) == [0, 40, 80, 120]


def test_agreement_needs_two_and_a_majority():
    """Two agreeing offsets out of three agree; one of two, or two of four, do not."""
    assert hum_evidence.agreeing_offset([0.1, 0.2, 2.0], 0.5) == pytest.approx(0.15)
    assert hum_evidence.agreeing_offset([0.1, 2.0], 0.5) is None
    assert hum_evidence.agreeing_offset([0.1, None, 3.0, 2.0], 0.5) is None


def test_held_series_needs_two_upper_lines_and_a_steady_lowest():
    """One upper line, a weak lowest line, or a moving one is not held hum."""
    signal = _hiss(7)[: RATE * 20]
    assert not hum_evidence.held_series(signal, RATE, [(3, 150.0, 1.0)], lambda _h: 1.0)
    gated = [(2, 100.0, 1.0), (3, 150.0, 1.0)]
    assert not hum_evidence.held_series(signal, RATE, gated, lambda _h: 1.0)
    with patch.object(hum_evidence, "quiet_frame_prominence_db", return_value=9.0):
        assert hum_evidence.held_series(signal, RATE, gated, lambda _h: 1.0)
        assert not hum_evidence.held_series(signal, RATE, gated, lambda _h: 0.25)


def test_prominence_of_a_short_signal_is_zero():
    """Too short for the frame transform reads 0 dB."""
    assert hum_evidence.quiet_frame_prominence_db(np.zeros(100), RATE, 100.0) == 0.0


def test_refine_across_falls_back_on_a_short_file():
    """One stretch only: the opening-stretch refinement."""
    with patch.object(hum_cancel, "refine_f0", return_value=50.1) as refine:
        assert hum_cancel.refine_across(np.zeros(1000), RATE, 50.0, [2]) == 50.1
    refine.assert_called_once()


def test_own_evidence_series_too_short():
    """Too short for the quiet spectrum keeps the detected fundamental with no lines."""
    assert hum_cancel.own_evidence_series(np.zeros(1000), RATE, 50.0, 8) == (50.0, [])


def test_on_series_share_of_a_short_file():
    """No readable stretch: a share of zero."""
    assert hum_cancel.on_series_share(np.zeros(1000), RATE, 50.0, 2) == 0.0
