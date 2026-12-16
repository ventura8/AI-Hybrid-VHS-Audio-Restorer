"""The defect map (modules/defect_map.py): clean noise, streaming, the contract and the cache."""

import json

import numpy as np
import pytest

from modules import defect_map
from tests.unit.defect_audio import RATE, SEEDS, hum, noise, whine, with_clicks, write


def test_clean_noise_has_no_events_over_ten_seeds(tmp_path):
    for seed in SEEDS:
        assert defect_map.build_defect_map(write(tmp_path, noise(seed, 12.0, 2)), sha="s")["events"] == []


def _starts(found, kind=None):
    return [(event["type"], event["start"]) for event in found["events"] if kind in (None, event["type"])]


def test_streaming_matches_one_block_and_keeps_a_boundary_click_once(tmp_path, monkeypatch):
    audio, _truth = with_clicks(7)
    boundary = 4 * RATE
    audio[slice(boundary - 2, boundary + 3), 0] += 0.3
    path = write(tmp_path, audio)
    whole = defect_map.build_defect_map(path, sha="s")
    monkeypatch.setattr(defect_map, "BLOCK_S", 4.0)
    blocked = defect_map.build_defect_map(path, sha="s")
    assert _starts(blocked) == _starts(whole)
    assert sum(1 for e in defect_map.events_of(blocked, "click") if e["start"] <= boundary <= e["end"]) == 1


@pytest.mark.parametrize("tail", [1, 1023])
def test_short_final_block_still_contributes_its_peak(tmp_path, tail):
    audio = np.zeros((2048 + tail, 2))
    audio[-1] = (0.5, -0.75)
    peaks, offset = defect_map.file_levels(write(tmp_path, audio), 2048)
    np.testing.assert_array_equal(peaks, [[0.5, 0.0], [0.0, 0.75]])
    assert np.isfinite(offset)


def test_mute_extending_beyond_the_block_context_is_one_complete_event(tmp_path, monkeypatch):
    monkeypatch.setattr(defect_map, "BLOCK_S", 4.0)
    audio = np.tile([0.125, -0.125], 4 * RATE)
    start, stop = 7 * RATE // 2, 13 * RATE // 2
    audio[start:stop] = 0.0
    found = defect_map.build_defect_map(write(tmp_path, audio[:, None]))
    assert [(e["start"], e["end"]) for e in defect_map.events_of(found, "dropout")] == [(start, stop)]


def test_streaming_keeps_the_span_kinds(tmp_path, monkeypatch):
    path = write(tmp_path, whine(4, 15625.0, 0.015))
    whole = defect_map.build_defect_map(path, sha="s")
    monkeypatch.setattr(defect_map, "BLOCK_S", 4.0)
    assert _starts(defect_map.build_defect_map(path, sha="s"), "whistle") == _starts(whole, "whistle")


def test_contract_fields(tmp_path):
    audio, _truth = with_clicks(1, count=3)
    path = write(tmp_path, audio)
    found = defect_map.build_defect_map(path)
    assert set(found) == {"version", "settings", "sample_rate", "source_sha", "events"}
    assert (found["version"], found["sample_rate"], found["source_sha"]) == (defect_map.VERSION, RATE, defect_map.source_sha(path))
    assert found["events"]
    assert _event_shapes(found["events"]) == {(True, True, int, True)}
    json.dumps(found)


def _event_shapes(events):
    """Per event: whether it has exactly the contract's keys, a known type, an int start, and a positive length."""
    keys = {"type", "start", "end", "channel", "severity", "meta"}
    return {(set(e) == keys, e["type"] in defect_map.EVENT_TYPES, type(e["start"]), e["end"] > e["start"]) for e in events}


def test_cache_round_trip_and_keys(tmp_path):
    path = write(tmp_path, noise(1, 3.0))
    work = tmp_path / "work"
    work.mkdir()
    assert defect_map.load(work, path) is None
    built = defect_map.defect_map_for(path, work)
    assert defect_map.load(work, path) == built
    assert defect_map.load(work, sha="other") is None
    assert defect_map.load(work) is None


def test_cache_refuses_another_version_and_bad_json(tmp_path):
    path = write(tmp_path, noise(1, 3.0))
    defect_map.defect_map_for(path, tmp_path)
    cache = tmp_path / defect_map.CACHE_NAME
    stored = json.loads(cache.read_text(encoding="utf-8"))
    stored["version"] = defect_map.VERSION + 1
    cache.write_text(json.dumps(stored), encoding="utf-8")
    assert defect_map.load(tmp_path, path) is None
    cache.write_text("{not json", encoding="utf-8")
    assert defect_map.load(tmp_path, path) is None
    cache.write_text("[]", encoding="utf-8")
    assert defect_map.load(tmp_path, path) is None


def test_cached_map_is_not_rebuilt(tmp_path, monkeypatch):
    path = write(tmp_path, noise(1, 3.0))
    first = defect_map.defect_map_for(path, tmp_path)
    monkeypatch.setattr(defect_map, "build_defect_map", lambda *_args: pytest.fail("rebuilt"))
    assert defect_map.defect_map_for(path, tmp_path) == first


def test_a_changed_source_is_rebuilt(tmp_path):
    path = write(tmp_path, noise(1, 3.0))
    defect_map.defect_map_for(path, tmp_path)
    write(tmp_path, hum(1)[: 9 * RATE])
    assert defect_map.events_of(defect_map.defect_map_for(path, tmp_path), "hum")


def test_events_of_rejects_an_unknown_type():
    with pytest.raises(ValueError):
        defect_map.events_of({"events": []}, "hiss")


@pytest.mark.parametrize("seconds", [0.0, 0.5, 3.0])
def test_short_or_silent_input_yields_an_empty_map(tmp_path, seconds):
    # A 0-frame stream (two IA clips extract to one) used to raise "need at least one array to concatenate".
    path = write(tmp_path, np.zeros((int(seconds * RATE), 2)))
    built = defect_map.build_defect_map(path, sha="x")
    assert built["events"] == []
    assert built["sample_rate"] == RATE
