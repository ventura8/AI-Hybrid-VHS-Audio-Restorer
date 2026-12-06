"""APL's physical repair with a defect map (`two_pass_defect_repair`): the events repaired alone, azimuth as before."""

from unittest.mock import patch

import soundfile as sf

from modules import physical_repair
from tests.unit.test_event_repair import CLICK, _clean, _damaged, _event, _map, _outside, _write


def test_physical_repair_with_an_empty_map_runs_as_today(tmp_path):
    """An empty event list leaves the gated stages deciding, byte for byte."""
    source = _write(tmp_path, "source.wav", _clean())
    strategy = {"profile": {}, "defect_map": _map()}
    with patch.object(physical_repair, "_cli_available", return_value=True):
        today = physical_repair.apply_when_needed(source, tmp_path, strategy={"profile": {}})
        with_map = physical_repair.apply_when_needed(source, tmp_path, strategy=strategy)
    assert with_map == today == source


def test_physical_repair_with_an_empty_map_runs_the_gated_stages_as_today(tmp_path):
    """A click-flagged tape whose map lists nothing runs decrackle on the whole file, exactly as without a map."""
    source = _write(tmp_path, "source.wav", _clean())
    produced = tmp_path / "decrackled.wav"
    produced.write_text("audio")
    calls = []
    with (
        patch.object(physical_repair, "_cli_available", return_value=True),
        patch.object(physical_repair, "detect_mute_spans", return_value=0),
        patch("modules.cathar._cathar_decrackle_step", side_effect=lambda wav, *_a, **_k: calls.append(wav) or produced),
        patch("modules.impulse_repair.depop", side_effect=lambda wav, *_a, **_k: wav),
    ):
        today = physical_repair.apply_when_needed(source, tmp_path, strategy={"profile": {"has_clicks": True}})
        with_map = physical_repair.apply_when_needed(source, tmp_path, strategy={"profile": {"has_clicks": True}, "defect_map": _map()})
    assert with_map == today == produced
    assert calls == [source, source]


def test_physical_repair_runs_the_event_repair_and_not_the_global_stages(tmp_path):
    clean = _clean()
    source = _write(tmp_path, "source.wav", _damaged(clean))
    strategy = {"profile": {"has_clicks": True, "has_clipping": True}, "defect_map": _map(_event("click", CLICK))}
    with (
        patch.object(physical_repair, "_steps") as steps,
        patch.object(physical_repair, "detect_mute_spans") as detect,
    ):
        produced = physical_repair.apply_when_needed(source, tmp_path, strategy=strategy)
    steps.assert_not_called()
    detect.assert_not_called()
    assert produced == tmp_path / "physical_repair" / "source_events.wav"
    repaired = sf.read(str(produced), dtype="float32")[0]
    original = sf.read(str(source), dtype="float32")[0]
    keep = _outside(len(original), strategy["defect_map"]["events"])
    assert repaired[keep].tobytes() == original[keep].tobytes()


def test_physical_repair_at_events_still_corrects_azimuth(tmp_path):
    source = _write(tmp_path, "source.wav", _damaged(_clean()))
    aligned = tmp_path / "aligned.wav"
    aligned.write_text("audio")
    strategy = {"profile": {"azimuth_delay_ms": 0.3}, "defect_map": _map(_event("click", CLICK))}
    with (
        patch.object(physical_repair, "_cli_available", return_value=True),
        patch("modules.cathar._cathar_azimuth_step", return_value=aligned) as azimuth,
    ):
        assert physical_repair.apply_when_needed(source, tmp_path, strategy=strategy) == aligned
    assert azimuth.call_args.args[0] == tmp_path / "physical_repair" / "source_events.wav"


def test_physical_repair_at_events_without_the_cli_skips_only_azimuth(tmp_path):
    source = _write(tmp_path, "source.wav", _damaged(_clean()))
    strategy = {"profile": {"azimuth_delay_ms": 0.3}, "defect_map": _map(_event("click", CLICK))}
    with patch.object(physical_repair, "_cli_available", return_value=False):
        assert physical_repair.apply_when_needed(source, tmp_path, strategy=strategy) == tmp_path / "physical_repair" / "source_events.wav"
