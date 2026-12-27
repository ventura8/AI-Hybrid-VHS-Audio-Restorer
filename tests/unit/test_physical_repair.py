"""Tests for the physical tape damage repair stage.

The stage exists because `auto_pure_linear` repaired none of it: clicks, dropouts,
saturation and azimuth skew all survived the mode. Four cathar stages earned a place against
paired fixtures and three were rejected for making undamaged material worse, so what these
tests pin is the gating -- a stage that runs on material without its defect is the failure
mode, not an inefficiency. Applied blanket-fashion `decrackle` scores -11.09 dB on material
whose only defect is azimuth skew.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from modules import physical_repair
from tests.unit.wav_bytes import stable_bytes

RATE = 44100


@pytest.fixture(name="quiet_wav")
def _quiet_wav(tmp_path):
    """A stand-in path; gating tests patch detection rather than reading audio."""
    wav = tmp_path / "source.wav"
    wav.write_text("audio")
    return wav


def _speech_like(tmp_path, name, mutes=(), pause=False, bias=0.0):
    """Writes running audio, optionally punched through with mutes, given a long pause, or DC-biased."""
    rng = np.random.default_rng(7)
    samples = rng.normal(0.0, 0.15, RATE * 4).astype(np.float32)
    for start_s in mutes:
        start = int(start_s * RATE)
        stop = start + RATE // 20
        samples[start:stop] = 0.0
    if pause:
        pause_end = RATE * 2
        samples[RATE:pause_end] = 0.0
    samples = samples + np.float32(bias)
    path = tmp_path / name
    sf.write(str(path), samples, RATE, subtype="FLOAT")
    return path


def test_a_dropout_is_detected(tmp_path):
    """A short hole punched through running audio is what the inpainter is for."""
    assert physical_repair.detect_mute_spans(_speech_like(tmp_path, "drop.wav", mutes=(1.0, 2.0))) == 2


def test_a_dropout_on_a_biased_capture_is_still_detected(tmp_path):
    """A digitiser's DC bias puts the dropout at the bias level, not at zero.

    On a worn-tape fixture carrying both faults every dropout went uncounted: the hole sat
    at 0.03, some 30 dB above the silence threshold, until the bias was taken out first.
    """
    assert physical_repair.detect_mute_spans(_speech_like(tmp_path, "biased.wav", mutes=(1.0, 2.0), bias=0.03)) == 2


def test_running_audio_reports_no_dropout(tmp_path):
    """Undamaged material must not trigger the stage."""
    assert physical_repair.detect_mute_spans(_speech_like(tmp_path, "clean.wav")) == 0


def test_a_long_silence_is_not_a_dropout(tmp_path):
    """A pause between phrases is silence too, and filling it would invent audio.

    Depth alone cannot separate the two: synthesised speech carries genuine digital silence
    between phrases, and a depth-only test found fourteen of them in every clean reference.
    """
    assert physical_repair.detect_mute_spans(_speech_like(tmp_path, "pause.wav", pause=True)) == 0


def test_unreadable_audio_reports_nothing(tmp_path):
    """An unmeasurable input is skipped rather than guessed at."""
    with patch.object(physical_repair, "_read_audio_for_analysis", return_value=(None, 0)):
        assert physical_repair.detect_mute_spans(tmp_path / "missing.wav") == 0


def test_the_stage_is_switchable(quiet_wav, tmp_path):
    """The whole stage can be switched off without touching the chain."""
    with patch.object(physical_repair, "APL_ENABLE_PHYSICAL_REPAIR", False):
        assert physical_repair.apply_when_needed(quiet_wav, tmp_path) == quiet_wav


def test_undamaged_audio_is_returned_untouched(quiet_wav, tmp_path):
    """Nothing detected means nothing runs, and the chain continues with its input."""
    with patch.object(physical_repair, "detect_mute_spans", return_value=0):
        assert physical_repair.apply_when_needed(quiet_wav, tmp_path, strategy={"profile": {}}) == quiet_wav


def test_each_stage_is_gated_on_its_own_defect(quiet_wav):
    """Only the detected defects are scheduled; the rest are not run at all."""
    strategy = {"profile": {"has_clicks": True, "has_clipping": False, "azimuth_delay_ms": 0.0}}
    with patch.object(physical_repair, "detect_mute_spans", return_value=0):
        plan = physical_repair._stage_plan(quiet_wav, strategy)
    assert plan == {"depop": True, "decrackle": True, "declip": False, "azimuth": False, "inpaint": False}


def test_pop_removal_runs_ahead_of_decrackle_and_can_be_switched_off(quiet_wav):
    """The pop stage shares decrackle's gate, runs first, and a zero threshold leaves it out."""
    strategy = {"profile": {"has_clicks": True}}
    with patch.object(physical_repair, "detect_mute_spans", return_value=0):
        plan = physical_repair._stage_plan(quiet_wav, strategy)
        assert list(plan)[:2] == ["depop", "decrackle"]
        with patch.object(physical_repair, "APL_DEPOP_THRESHOLD", 0.0):
            assert physical_repair._stage_plan(quiet_wav, strategy)["depop"] is False


def test_negligible_azimuth_skew_is_left_alone(quiet_wav):
    """Below the detector's own resolution the correction is noise, not a fix."""
    strategy = {"profile": {"azimuth_delay_ms": 0.01}}
    with patch.object(physical_repair, "detect_mute_spans", return_value=0):
        assert physical_repair._stage_plan(quiet_wav, strategy)["azimuth"] is False


def test_a_malformed_strategy_does_not_decide_a_stage():
    """Strategy shapes vary across callers, so the gate reads defensively."""
    assert physical_repair._profile_value(None, "has_clicks", False) is False
    assert physical_repair._profile_value({"profile": {"has_clicks": "yes"}}, "has_clicks", False) is False
    assert physical_repair._profile_value({"profile": {"has_clicks": 1}}, "has_clicks", False) is False


def test_an_integer_delay_counts_as_a_number_and_a_boolean_does_not(quiet_wav):
    """A profile that carries the skew as 1 rather than 1.0 still triggers the repair; True does not."""
    assert physical_repair._profile_value({"profile": {"azimuth_delay_ms": 1}}, "azimuth_delay_ms", 0.0) == 1
    assert physical_repair._profile_value({"profile": {"azimuth_delay_ms": True}}, "azimuth_delay_ms", 0.0) == 0.0
    with patch.object(physical_repair, "detect_mute_spans", return_value=0):
        assert physical_repair._stage_plan(quiet_wav, {"profile": {"azimuth_delay_ms": 1}})["azimuth"] is True


def test_missing_cathar_binary_falls_back_to_the_unrepaired_chain(quiet_wav, tmp_path):
    """A host that never provisioned the CLI must still be able to run this mode."""
    with (
        patch.object(physical_repair, "detect_mute_spans", return_value=3),
        patch("modules.cathar._require_cathar_binary", side_effect=FileNotFoundError("cathar")),
    ):
        assert physical_repair.apply_when_needed(quiet_wav, tmp_path, strategy={"profile": {}}) == quiet_wav


def test_detected_damage_is_repaired(quiet_wav, tmp_path):
    """A capture with clicks gets decrackle, which is the stage that measured best for them."""
    produced = tmp_path / "decrackled.wav"
    produced.write_text("audio")
    strategy = {"profile": {"has_clicks": True}}
    with (
        patch.object(physical_repair, "detect_mute_spans", return_value=0),
        patch("modules.cathar._require_cathar_binary"),
        patch("modules.cathar._cathar_decrackle_step", return_value=produced) as mock_decrackle,
        patch("modules.cathar._cathar_declip_step") as mock_declip,
    ):
        assert physical_repair.apply_when_needed(quiet_wav, tmp_path, strategy=strategy) == produced
    mock_decrackle.assert_called_once()
    mock_declip.assert_not_called()


def test_a_failed_repair_leaves_the_audio_usable(quiet_wav, tmp_path):
    """A failure here must not take the restoration down with it."""
    strategy = {"profile": {"has_clicks": True}}
    with (
        patch.object(physical_repair, "detect_mute_spans", return_value=0),
        patch("modules.cathar._require_cathar_binary"),
        patch("modules.cathar._cathar_decrackle_step", side_effect=RuntimeError("cathar exploded")),
    ):
        assert physical_repair.apply_when_needed(quiet_wav, tmp_path, strategy=strategy) == Path(quiet_wav)


def test_the_rejected_stages_are_not_wired_in():
    """`repair` and `deplosive` make undamaged material measurably worse.

    Measured on fixtures carrying no physical damage, `repair` scores -15.89 dB and lifts
    injected error to -4.68 dB against the programme; `deplosive` -5.60 and -15.61. Neither
    belongs in a mode whose advantage is that it disturbs the programme less.
    """
    source = Path(physical_repair.__file__).read_text(encoding="utf-8")
    assert "_cathar_repair_step" not in source
    assert "_cathar_deplosive_step" not in source
    assert "_cathar_declick_step" not in source


def _write(path, data, rate=8000):
    sf.write(str(path), np.asarray(data, dtype=np.float32), rate, subtype="FLOAT")
    return path


def test_event_ranges_read_only_their_kind():
    """Two-pass events reach a stage by kind; a malformed or empty strategy hands none."""
    strategy = {"repair_events": [{"kind": "clicks", "start_s": 1.0, "stop_s": 1.5}, {"kind": "dropout", "start_s": 2.0, "stop_s": 2.1}]}
    assert physical_repair.event_ranges(strategy, "clicks") == [(1.0, 1.5)]
    assert physical_repair.event_ranges(strategy, "dropout") == [(2.0, 2.1)]


def test_event_ranges_skip_empty_events_and_strategies():
    assert physical_repair.event_ranges({"repair_events": [{"kind": "clicks", "start_s": 1.0, "stop_s": 1.0}]}, "clicks") == []
    assert physical_repair.event_ranges(None, "clicks") == []
    assert physical_repair.event_ranges({}, "clicks") == []


def test_splice_keeps_the_repair_only_inside_its_range():
    """Outside the range (and its edge fades) every sample is the base's; inside, the repair's."""
    rate = 8000
    base = np.zeros((rate, 2), dtype=np.float32)
    repaired = np.ones((rate, 2), dtype=np.float32)
    out = physical_repair.splice_ranges(base, repaired, [(0.5, 0.6), (2.0, 3.0)], rate)
    fade = int(physical_repair.EVENT_FADE_S * rate)
    assert np.all(out[slice(0, 4000 - fade)] == 0.0)
    assert np.all(out[slice(4800 + fade, rate)] == 0.0)
    assert np.all(out[slice(4000, 4800)] == 1.0)
    assert 0.0 < out[4000 - fade // 2, 0] < 1.0


def test_splice_handles_mono_and_a_range_at_the_start():
    out = physical_repair.splice_ranges(np.zeros(100), np.ones(100), [(0.0, 0.002)], 8000)
    assert out[0] > 0.0
    assert out[99] == 0.0


def test_splice_repairs_an_event_at_the_file_edges_in_full():
    """An edge clamped to the file's start or end is not ramped: the first and last samples take the repair whole."""
    rate = 8000
    out = physical_repair.splice_ranges(np.zeros(rate), np.ones(rate), [(0.0, 0.01), (0.99, 1.0)], rate)
    fade = int(physical_repair.EVENT_FADE_S * rate)
    assert np.all(out[slice(0, 80)] == 1.0)
    assert np.all(out[slice(rate - 80, rate)] == 1.0)
    assert 0.0 < out[80 + fade // 2] < 1.0


def test_click_event_runs_decrackle_inside_its_range_on_a_click_free_file(tmp_path):
    """A click burst enables decrackle for its range though the file-level verdict is off; nothing outside moves."""
    rate = 8000
    source = _write(tmp_path / "source.wav", np.zeros(rate))
    produced = _write(tmp_path / "decrackled.wav", np.full(rate, 0.5))
    strategy = {"profile": {}, "repair_events": [{"kind": "clicks", "start_s": 0.25, "stop_s": 0.5}]}
    with (
        patch.object(physical_repair, "detect_mute_spans", return_value=0),
        patch("modules.cathar._require_cathar_binary"),
        patch("modules.cathar._cathar_decrackle_step", return_value=produced) as mock_decrackle,
        patch("modules.cathar._cathar_inpaint_step") as mock_inpaint,
    ):
        result = physical_repair.apply_when_needed(source, tmp_path, strategy=strategy)
    mock_decrackle.assert_called_once()
    mock_inpaint.assert_not_called()
    data, _ = sf.read(str(result))
    assert np.all(data[slice(2000, 4000)] == 0.5)
    assert np.all(data[slice(0, 1900)] == 0.0)
    assert np.all(data[slice(4100, rate)] == 0.0)


def test_dropout_event_inpaints_inside_its_range_only(tmp_path):
    rate = 8000
    source = _write(tmp_path / "source.wav", np.zeros(rate))
    produced = _write(tmp_path / "inpainted.wav", np.full(rate, 0.25))
    strategy = {"repair_events": [{"kind": "dropout", "start_s": 0.5, "stop_s": 0.55}]}
    with (
        patch.object(physical_repair, "detect_mute_spans", return_value=0),
        patch("modules.cathar._require_cathar_binary"),
        patch("modules.cathar._cathar_inpaint_step", return_value=produced),
    ):
        result = physical_repair.apply_when_needed(source, tmp_path, strategy=strategy)
    data, _ = sf.read(str(result))
    assert np.all(data[slice(4000, 4400)] == 0.25)
    assert data[100] == 0.0
    assert data[7000] == 0.0


def test_an_event_stage_the_plan_ran_is_not_run_again(quiet_wav, tmp_path):
    """A file-level decrackle already covers the click events; a failed event stage leaves the audio as it was."""
    strategy = {"repair_events": [{"kind": "clicks", "start_s": 0.0, "stop_s": 0.1}]}
    assert physical_repair.repair_events(quiet_wav, tmp_path, strategy, plan={"decrackle": True}) == quiet_wav
    assert physical_repair.repair_events(quiet_wav, tmp_path, None) == quiet_wav
    with patch("modules.cathar._cathar_decrackle_step", side_effect=RuntimeError("boom")):
        assert physical_repair.repair_events(quiet_wav, tmp_path, strategy) == Path(quiet_wav)


def _old_confined_splice(base_wav, repaired_wav, ranges, target):
    """The splice as `_confined` wrote it before streaming: both files whole in memory."""
    base, rate = sf.read(str(base_wav), dtype="float32", always_2d=True)
    repaired, _ = sf.read(str(repaired_wav), dtype="float32", always_2d=True)
    sf.write(str(target), physical_repair.splice_ranges(base, repaired, ranges, rate), rate, subtype="FLOAT")
    return target


SPLICE_CASES = [
    (2, 8000, 8000, [(0.5, 0.6), (0.55, 0.7), (0.0, 0.01), (0.99, 1.0)], 777),
    (1, 8001, 7990, [(0.2, 0.2004), (0.9, 1.2)], 100),
    (2, 44100, 44100, [(0.25, 0.5)], 1 << 20),
    (2, 3000, 3000, [(0.1, 0.11), (0.3, 0.2)], 1),
]


@pytest.mark.parametrize("channels, base_frames, repaired_frames, ranges, block", SPLICE_CASES)
def test_the_streamed_splice_writes_the_whole_file_splice_bytes(
    tmp_path, monkeypatch, channels, base_frames, repaired_frames, ranges, block
):
    monkeypatch.setattr(physical_repair.wav_blocks, "BLOCK", block)
    rng = np.random.default_rng(base_frames)
    base_wav, repaired_wav = tmp_path / "base.wav", tmp_path / "rep.wav"
    sf.write(str(base_wav), rng.uniform(-1, 1, (base_frames, channels)).astype(np.float32), 8000, subtype="FLOAT")
    sf.write(str(repaired_wav), rng.uniform(-1, 1, (repaired_frames, channels)).astype(np.float32), 8000, subtype="FLOAT")
    expected = _old_confined_splice(base_wav, repaired_wav, ranges, tmp_path / "old.wav")
    produced = physical_repair.splice_files(base_wav, repaired_wav, ranges, tmp_path / "new.wav")
    assert stable_bytes(produced) == stable_bytes(expected)


@pytest.mark.parametrize("rate, channels", [(16000, 2), (8000, 1)])
def test_the_streamed_splice_refuses_another_rate_or_channel_count(tmp_path, rate, channels):
    sf.write(str(tmp_path / "base.wav"), np.zeros((100, 2), dtype=np.float32), 8000, subtype="FLOAT")
    sf.write(str(tmp_path / "rep.wav"), np.zeros((100, channels), dtype=np.float32), rate, subtype="FLOAT")
    with pytest.raises(ValueError, match="rate and channel count"):
        physical_repair.splice_files(tmp_path / "base.wav", tmp_path / "rep.wav", [(0.0, 0.001)], tmp_path / "out.wav")


def test_splice_ranges_refuses_another_channel_layout():
    with pytest.raises(ValueError, match="channel layouts differ"):
        physical_repair.splice_ranges(np.zeros((10, 2)), np.zeros((10, 1)), [(0.0, 0.001)], 8000)
