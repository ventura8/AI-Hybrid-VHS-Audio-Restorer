"""Short digital mutes in verified repair with an ordinary pass-one map."""

import numpy as np
import pytest
import soundfile as sf

from modules import two_pass_presets, verified_mutes, verified_repair

RATE = 16000


def _programme():
    time = np.arange(2 * RATE) / RATE
    wave = 0.15 * np.sin(2 * np.pi * 311 * time) + 0.003
    return np.column_stack((wave, wave)).astype(np.float32)


def test_unmapped_mute_across_block_boundary_is_repaired_once():
    audio = _programme()
    start, stop = RATE - 11, RATE + 24
    audio[start:stop] = 0
    events = verified_mutes.missing(audio, RATE, [])
    assert [(event["start"], event["end"]) for event in events] == [(start, stop)]
    assert not verified_mutes.missing(audio, RATE, events)
    repaired, kept = verified_repair.repair_array(audio, RATE, {"version": 2, "sample_rate": RATE, "events": []})
    assert kept == 1
    assert np.any(repaired[start:stop])
    np.testing.assert_array_equal(repaired[:start], audio[:start])
    np.testing.assert_array_equal(repaired[stop:], audio[stop:])


def test_only_bounded_all_channel_gaps_with_live_flanks_qualify():
    audio = _programme()
    audio[:100] = 0
    audio[200:250, 0] = 0
    audio[400:410] = 0
    audio[600:650, 1] = -audio[600:650, 0]
    audio[700:1200] *= 1e-5
    audio[1200:1250] = 0
    audio[2000:9000] = 0
    audio[-100:] = 0
    assert not verified_mutes.missing(audio, RATE, [])


def test_empty_map_reaches_both_production_mute_scans(tmp_path, monkeypatch):
    monkeypatch.setattr(verified_repair.cfg, "TWO_PASS_VERIFIED_REPAIR", True)
    audio = _programme()
    start, stop = RATE - 11, RATE + 24
    audio[start:stop] = 0
    source = tmp_path / "source.wav"
    sf.write(source, audio, RATE, subtype="FLOAT")
    strategy = {"defect_map": {"version": 2, "sample_rate": RATE, "events": []}}
    folder = tmp_path / "planned_apl"
    repaired, marked = verified_repair.after_precondition(source, strategy, folder)
    assert not verified_repair.skip_engine_repairs(marked)
    unmasked = verified_repair.after_engine(source, marked, folder)
    expected, _ = verified_repair.repair_array(audio, RATE, strategy["defect_map"])
    for path in (repaired, unmasked):
        assert path != source
        np.testing.assert_array_equal(sf.read(path)[0], expected)


@pytest.mark.parametrize("preset", ["planned_apl", "planned_cathar"])
def test_planned_overlay_recovers_unmapped_mute_without_touching_safe_source(tmp_path, monkeypatch, preset):
    parent = {"two_pass_verified_repair": False}
    monkeypatch.setattr(verified_repair.cfg, "TWO_PASS_VERIFIED_REPAIR", False)
    audio = _programme()
    start, stop = RATE - 11, RATE + 24
    audio[start:stop] = 0
    source = tmp_path / "source.wav"
    sf.write(source, audio, RATE, subtype="FLOAT")
    strategy = {"defect_map": {"version": 2, "sample_rate": RATE, "events": []}}
    safe, _ = verified_repair.after_precondition(source, strategy, tmp_path / "incumbent")
    child = two_pass_presets.overlay(parent, two_pass_presets.default_presets()[preset]["overrides"])
    with monkeypatch.context() as local:
        local.setattr(verified_repair.cfg, "TWO_PASS_VERIFIED_REPAIR", child["two_pass_verified_repair"])
        repaired, _ = verified_repair.after_precondition(source, strategy, tmp_path / preset)
    np.testing.assert_array_equal(sf.read(safe)[0], audio)
    assert np.any(sf.read(repaired)[0][start:stop])
    assert not verified_repair.enabled()


def test_a_missed_mute_gets_each_channels_own_edges_under_unequal_delays(monkeypatch):
    monkeypatch.setattr(verified_mutes, "_gaps", lambda *_: iter([(1022, 1100, -40.0)]))
    audio = np.zeros((10, 2), dtype=np.float32)
    found = verified_mutes.missing(audio, RATE, [], (22, 0))
    assert [(event["channel"], event["start"], event["end"]) for event in found] == [(0, 1022, 1122), (1, 1000, 1100)]
    (shared,) = verified_mutes.missing(audio, RATE, [], (0, 0))
    assert (shared["channel"], shared["start"], shared["end"]) == (None, 1022, 1100)
