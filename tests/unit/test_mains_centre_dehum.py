"""`mains_notch_center: measured` reaches cathar dehum and APL hum_cancel: both work on the scan's f0'.

cathar's family dehum cuts 52.12 Hz hum 0 dB (adaptive); `dehum --freq 52.12` cuts it 69.9 dB. hum_cancel's
`detect_mains_hz` reads 50 or 60 only and `refine_f0` moves 0.5 Hz, so it refused or cancelled the wrong lines
(v151_v2_confirm/NOTCH_MEASURED.md). 'nominal', `cathar_dehum_freq` 0 or 50/60, or no centre keep every command
line and plan as before.
"""

from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from modules import cathar, cathar_repair_apl, hum_cancel

RATE = 44100
SECONDS = 8.0


def _strategy(centre=52.12, notch=50.0):
    filters = {"notch_hz": notch, **({"notch_centre_hz": centre} if centre else {})}
    return {"precondition_filters": filters, "profile": dict(filters)}


def _recorder(calls):
    def record(cmd, *_args, **_kwargs):
        calls.append(list(cmd))
        return _args[1] if len(_args) > 1 else None

    return record


def _dehum_lines(tmp_path, strategy, centre_mode="measured", dehum_freq="scanner"):
    calls = []
    with (
        patch.object(cathar, "MAINS_NOTCH_CENTER", centre_mode),
        patch.object(cathar, "CATHAR_DEHUM_FREQ", dehum_freq),
        patch.object(cathar, "CATHAR_ENABLE_DEHUM", True),
        patch.object(cathar, "CATHAR_ENABLE_DECLIP", False),
        patch.object(cathar, "CATHAR_ENABLE_REPAIR", False),
        patch.object(cathar, "CATHAR_ENABLE_DEWOW", False),
        patch.object(cathar, "CATHAR_ENABLE_DEREVERB", False),
        patch("modules.cathar._run_cathar_step", side_effect=_recorder(calls)),
    ):
        centre = cathar._measured_dehum_centre(strategy)
        cathar._cathar_repair_pass(
            tmp_path / "in.wav", tmp_path, notch_freq=50.0, repair=False, declip=False, **cathar._centre_kwargs(centre)
        )
    return [cmd[:3] for cmd in calls if cmd[0] == "dehum"]


def test_measured_with_a_centre_passes_f0_prime_to_dehum(tmp_path):
    assert _dehum_lines(tmp_path, _strategy()) == [["dehum", "--freq", "52.12"]]


@pytest.mark.parametrize(
    ("strategy", "mode", "dehum_freq"),
    [
        (_strategy(), "nominal", "scanner"),
        (_strategy(centre=0.0), "measured", "scanner"),
        (_strategy(), "measured", 50.0),
        (None, "measured", "scanner"),
    ],
)
def test_nominal_or_no_centre_keeps_the_family(tmp_path, strategy, mode, dehum_freq):
    assert _dehum_lines(tmp_path, strategy, mode, dehum_freq) == [["dehum", "--freq", "50"]]


def test_autodetect_wins_over_a_centre():
    with patch.object(cathar, "CATHAR_DEHUM_FREQ", 0), patch.object(cathar, "MAINS_NOTCH_CENTER", "measured"):
        assert cathar._measured_dehum_centre(_strategy()) == 0.0
    assert cathar._dehum_freq_arg(50.0, True, 52.12) == "0"
    assert cathar._dehum_freq_arg(0.0, False, 52.12) is None
    assert cathar._dehum_freq_arg(100.0, False, 52.123) == "52.12"


def test_the_nominal_pipeline_calls_keep_their_arguments(tmp_path):
    """Off, the dehum step is called with exactly the keywords it always had (no `centre`)."""
    with (
        patch.object(cathar, "CATHAR_ENABLE_DEHUM", True),
        patch.object(cathar, "CATHAR_ENABLE_DECLIP", False),
        patch.object(cathar, "CATHAR_ENABLE_REPAIR", False),
        patch.object(cathar, "_cathar_dehum_step", return_value="x") as step,
    ):
        cathar._cathar_analog_repair_pass("in.wav", tmp_path, notch_freq=50.0, repair=False, declip=False)
    assert "centre" not in step.call_args.kwargs


def test_the_event_repair_dehum_takes_the_centre(tmp_path):
    calls = []
    with (
        patch.object(cathar, "MAINS_NOTCH_CENTER", "measured"),
        patch.object(cathar, "CATHAR_DEHUM_FREQ", "scanner"),
        patch.object(cathar_repair_apl.config, "CATHAR_ENABLE_DEHUM", True),
        patch.object(cathar, "_run_confinable", side_effect=lambda _n, cmd, *_a: calls.append(cmd) or "out"),
    ):
        assert cathar_repair_apl._dehum("in.wav", tmp_path, (_strategy(), None)) == "out"
    assert calls[0][:3] == ["dehum", "--freq", "52.12"]


def _hum_wav(path, f0):
    t = np.arange(int(RATE * SECONDS)) / RATE
    hum = sum(0.05 * np.cos(2 * np.pi * f0 * k * t) for k in range(1, 9))
    signal = (hum + np.random.default_rng(2).normal(0.0, 0.01, t.size)).astype(np.float32)
    sf.write(str(path), np.stack([signal, signal], axis=1), RATE, subtype="FLOAT")
    return path


def test_hum_cancel_is_seeded_on_f0_prime(tmp_path):
    """52.12 Hz hum: measured plans its own lines; nominal reads the 50 Hz family and does not reach them."""
    source = _hum_wav(tmp_path / "hum.wav", 52.12)
    with patch.object(hum_cancel, "MAINS_NOTCH_CENTER", "measured"), patch.object(hum_cancel, "HUM_CANCEL_FAMILY_GUARD", True):
        plan, reason = hum_cancel._plan(source, strategy=_strategy())
    assert reason is None
    assert abs(plan[0] - 52.12) < 0.05
    with patch.object(hum_cancel, "MAINS_NOTCH_CENTER", "nominal"):
        nominal = hum_cancel._plan(source, strategy=_strategy())
    assert nominal[0] is None or abs(nominal[0][0] - 52.12) > 0.5


def test_hum_cancel_family_takes_the_centre_only_when_measured():
    with patch.object(hum_cancel, "HUM_CANCEL_FAMILY_GUARD", True):
        with patch.object(hum_cancel, "MAINS_NOTCH_CENTER", "measured"):
            assert hum_cancel._same_family(52.1, _strategy())
            assert hum_cancel._scanner_centre_hz(None) == 0.0
        with patch.object(hum_cancel, "MAINS_NOTCH_CENTER", "nominal"):
            assert not hum_cancel._same_family(52.1, _strategy())
            assert hum_cancel._scanner_centre_hz(_strategy()) == 0.0


def test_hum_cancel_without_a_centre_detects_as_before(tmp_path):
    with patch.object(hum_cancel, "MAINS_NOTCH_CENTER", "measured"), patch.object(hum_cancel, "detect_mains_hz", return_value=0.0) as det:
        assert hum_cancel._plan(tmp_path / "x.wav", strategy=_strategy(centre=0.0)) == (None, "no mains hum")
    det.assert_called_once()


def test_an_on_grid_line_beside_the_centre_keeps_dehum_and_hum_cancel_on_the_family(tmp_path):
    """`notch_keep_nominal`: one fundamental each, the family (the ffmpeg pairs take both)."""
    strategy = _strategy()
    strategy["precondition_filters"]["notch_keep_nominal"] = True
    assert _dehum_lines(tmp_path, strategy) == [["dehum", "--freq", "50"]]
    with patch.object(hum_cancel, "MAINS_NOTCH_CENTER", "measured"):
        assert hum_cancel._scanner_centre_hz(strategy) == 0.0


def _profile_only(notch=100.0, centre=0.0, keep=False):
    """A scan whose notch keys sit in the profile alone (the pre-conditioning settings carry none)."""
    profile = {"notch_hz": notch, **({"notch_centre_hz": centre} if centre else {}), **({"notch_keep_nominal": True} if keep else {})}
    return {"precondition_filters": {}, "profile": profile}


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [
        (_profile_only(), 0.0),
        (_profile_only(notch=120.0), 0.0),
        (_profile_only(centre=49.08), 49.08),
        (_profile_only(centre=49.08, keep=True), 0.0),
        (_profile_only(notch=0.0, centre=49.08), 0.0),
    ],
)
def test_dehum_takes_the_scan_centre_never_the_vote(strategy, expected):
    """A vote of 100 Hz with no centre once came back as `--freq 100`: the centred notch (the vote) was compared with
    the pre-conditioning notch's NOTCH_FREQ fallback (60). Only `notch_centre_hz` reaches dehum now."""
    with patch.object(cathar, "MAINS_NOTCH_CENTER", "measured"), patch.object(cathar, "CATHAR_DEHUM_FREQ", "scanner"):
        assert cathar._measured_dehum_centre(strategy) == expected


def test_profile_vote_without_a_centre_keeps_the_family_line(tmp_path):
    """A profile-only 100 Hz vote with no centre: dehum keeps `--freq 50`."""
    assert _dehum_lines(tmp_path, _profile_only()) == [["dehum", "--freq", "50"]]
