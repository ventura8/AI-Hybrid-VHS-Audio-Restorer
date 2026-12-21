"""Verified-repair helpers the first-build tests leave unread."""

import numpy as np
import pytest
import soundfile as sf

from modules import verified_attempts, verified_guard, verified_hum, verified_repair
from modules.ear import defect_clip, defect_excess

RATE = 8000


def _programme(seconds=1.0):
    time = np.arange(int(seconds * RATE)) / RATE
    mono = 0.2 * np.sin(2.0 * np.pi * 220.0 * time)
    return np.column_stack([mono, mono]).astype(np.float32)


def _write(path, audio):
    sf.write(str(path), audio, RATE, subtype="FLOAT")
    return path


def _click():
    return {"type": "click", "start": 2000, "end": 2005, "channel": None, "severity": 30.0, "meta": {}}


def _map(*events):
    return {"version": 2, "sample_rate": RATE, "events": list(events)}


def test_enabled_follows_the_key_or_a_marked_strategy(monkeypatch):
    monkeypatch.setattr(verified_repair.cfg, "TWO_PASS_VERIFIED_REPAIR", False)
    assert verified_repair.enabled() is False
    assert verified_repair.enabled({verified_repair.DONE_KEY: True}) is True
    monkeypatch.setattr(verified_repair.cfg, "TWO_PASS_VERIFIED_REPAIR", True)
    assert verified_repair.enabled() is True


def test_a_missing_map_leaves_the_source_and_the_array(tmp_path, monkeypatch):
    monkeypatch.setattr(verified_repair.cfg, "TWO_PASS_VERIFIED_REPAIR", True)
    source = _write(tmp_path / "clean.wav", _programme())
    assert verified_repair.cached_repair(source, {}, tmp_path / "cache") is source
    assert verified_repair.after_engine(source, {verified_repair.DONE_KEY: True}, tmp_path / "planned") is source
    repaired, kept = verified_repair.repair_array(_programme(), RATE, None)
    assert kept == 0
    assert repaired.shape == _programme().shape


def test_skip_engine_repairs_needs_the_mark_and_a_map():
    assert verified_repair.skip_engine_repairs(None) is False
    assert verified_repair.skip_engine_repairs({verified_repair.DONE_KEY: True}) is False
    marked = {verified_repair.DONE_KEY: True, "defect_map": _map(_click())}
    assert verified_repair.skip_engine_repairs(marked) is True


def test_event_signal_reads_one_channel_or_the_mix():
    audio = _programme()
    audio[:, 1] *= 0.5
    left = verified_repair._event_signal(audio, {**_click(), "channel": 0})
    mixed = verified_repair._event_signal(audio, _click())
    assert np.allclose(left, audio[:, 0])
    assert np.allclose(mixed, audio.mean(axis=1))


def test_placed_events_drop_empty_and_unknown_kinds():
    events = [_click(), {"type": "buzz", "start": 0, "end": 10}, {"type": "click", "start": 9000, "end": 9001}]
    placed = verified_repair._placed(_map(*events), RATE, 8000)
    assert [event["type"] for event in placed] == ["click"]
    assert verified_repair._map_of("nope") is None


def test_unknown_kinds_neither_place_a_repair_nor_disable_engine_repairs():
    unknown = _map({"type": "buzz", "start": 0, "end": 4})
    strategy = {"defect_map": unknown, verified_repair.DONE_KEY: True}
    assert verified_repair._placed(unknown, RATE, 8000) == []
    assert not verified_repair.skip_engine_repairs(strategy)
    assert verified_repair._map_of({"defect_map": {"version": -1}}) is None


def test_repair_file_keeps_the_source_when_nothing_is_audible(tmp_path):
    source = _write(tmp_path / "clean.wav", _programme())
    event = {"type": "click", "start": 2000, "end": 2005, "channel": None, "severity": 1.0, "meta": {}}
    assert verified_repair.repair_file(source, tmp_path / "out", _map(event)) is source


def test_an_unknown_kind_has_no_attempts():
    assert verified_attempts.attempts(_programme(), {"type": "buzz"}, RATE) == []


@pytest.mark.parametrize(
    "event",
    [
        _click(),
        {"type": "crackle", "start": 2000, "end": 2400, "channel": 0, "severity": 8.0, "meta": {}},
        {"type": "clip", "start": 2000, "end": 2064, "channel": None, "severity": 1.0, "meta": {}},
        {"type": "hum", "start": 0, "end": RATE, "channel": None, "severity": 20.0, "meta": {"mains_hz": 50.0}},
        {"type": "dropout", "start": 2000, "end": 2400, "channel": None, "severity": 40.0, "meta": {}},
    ],
)
def test_each_verified_kind_builds_attempts(event):
    assert isinstance(verified_attempts.attempts(_programme(4.0), event, RATE), list)


def test_attempt_channels_ignore_an_out_of_range_index():
    assert list(verified_attempts._channels({"channel": 9}, 2)) == []
    assert list(verified_attempts._channels({"channel": 1}, 2)) == [1]


def test_attempt_widen_and_empty_fill():
    audio = _programme()
    assert verified_attempts._widened(_click(), audio, 8)["start"] == 1992
    assert verified_attempts._widened(_click(), audio, 0)["start"] == 2000
    assert verified_attempts._fill_channels(audio, {**_click(), "end": 2000}, RATE, lambda *_a: True) is None


def test_guard_helpers_cover_empty_and_short_slices():
    assert verified_guard.fade_samples(RATE) >= 1
    assert verified_guard._mean_power([]) == verified_guard.POWER_FLOOR
    tone = _programme()
    assert verified_guard.span_depth(tone, (2000, 2400), RATE) >= 0.0
    assert verified_guard._profile_ok(tone, tone, (0, 8), RATE) is True


def test_hum_nominal_reads_the_event_fundamental():
    assert verified_hum._nominal({"meta": {"f0_hz": 60.0}}) == 60.0
    assert verified_hum._nominal({"meta": "nope"}) is None


def test_hum_channels_and_a_short_span():
    audio = _programme(4.0)
    assert verified_hum._channels({"channel": 1}, 2) == [1]
    assert verified_hum._channels({}, 2) == [0, 1]
    assert verified_hum.repair_span(audio, {"type": "hum", "start": 0, "end": 10, "channel": 0}, RATE) is audio


def test_clip_and_excess_helpers_cover_short_and_unknown_events():
    short = np.zeros(8)
    event = {"type": "clip", "start": 0, "end": 8, "channel": None, "severity": 1.0, "meta": {}}
    assert defect_clip.remaining_runs(short, event) == []
    assert defect_clip.clip_excess(short, event, RATE, 80.0) == 0.0
    assert defect_excess.event_excess(short, {"type": "buzz"}, RATE, 80.0) == 0.0
    dropout = {"type": "dropout", "start": 0, "end": 8, "channel": None, "severity": 1.0, "meta": {}}
    assert defect_excess.event_excess(np.ones(64), dropout, RATE, 80.0) >= 0.0
