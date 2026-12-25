"""Verified repair reads each mapped event where the azimuth delay moved it, shifted once whichever key holds the map."""

import numpy as np
import pytest
import soundfile as sf

from modules import two_pass_stamps, verified_cache, verified_repair

RATE = 44100
CLICKS = (RATE + 137, 2 * RATE + 411, 3 * RATE + 77)


def _tape():
    """A stereo programme with three audible clicks on the left channel."""
    time = np.arange(4 * RATE) / RATE
    tone = 0.08 * np.sin(2 * np.pi * 220 * time) + 0.03 * np.sin(2 * np.pi * 660 * time)
    tone += 1e-3 * np.random.default_rng(1).standard_normal(len(tone))
    audio = np.column_stack([tone, tone]).astype(np.float32)
    for start in CLICKS:
        audio[slice(start, start + 3), 0] += np.float32([0.6, -0.5, 0.3])
    return audio


def _delayed(audio, samples):
    """`audio` with the left channel `samples` late, as `adelay` leaves it."""
    out = audio.copy()
    out[samples:, 0] = audio[: len(audio) - samples, 0]
    out[:samples, 0] = 0
    return out


def _map(channel=0):
    events = [{"type": "click", "start": at, "end": at + 3, "channel": channel, "severity": 30.0, "meta": {}} for at in CLICKS]
    return {"version": 2, "sample_rate": RATE, "events": events}


def _strategy(delay_ms, **maps):
    return {"precondition_filters": {"azimuth_delay_ms": delay_ms}, **maps}


def _starts(strategy):
    return [(event["channel"], event["start"]) for event in verified_repair._map_of(strategy)["events"]]


@pytest.mark.parametrize("key", [verified_repair.MAP_KEY, "defect_map"])
@pytest.mark.parametrize(("delay_ms", "samples"), [(0.2, 9), (0.5, 22), (1.0, 44)])
def test_a_delayed_channel_is_repaired_where_its_clicks_are(tmp_path, monkeypatch, key, delay_ms, samples):
    monkeypatch.setattr(verified_repair.cfg, "TWO_PASS_VERIFIED_REPAIR", True)
    source = tmp_path / "clean.wav"
    audio = _delayed(_tape(), samples)
    sf.write(source, audio, RATE, subtype="FLOAT")
    repaired, marked = verified_repair.after_precondition(source, _strategy(delay_ms, **{key: _map()}), tmp_path / "planned_apl")
    written = sf.read(repaired, dtype="float32")[0]
    changed = np.flatnonzero(np.any(written != audio, axis=1))
    assert set(changed) <= {at + samples + step for at in CLICKS for step in range(-8, 12)}
    for at in CLICKS:
        assert np.max(np.abs(written[slice(at + samples, at + samples + 3), 0])) < 0.2
    # The unmask pass reads the engine output on the same timeline.
    unmasked = verified_repair.after_engine(source, marked, tmp_path / "planned_apl")
    np.testing.assert_array_equal(sf.read(unmasked, dtype="float32")[0], written)


@pytest.mark.parametrize("key", [verified_repair.MAP_KEY, "defect_map"])
def test_marking_the_strategy_never_shifts_the_map_twice(key):
    strategy = _strategy(0.5, **{key: _map()})
    expected = [(0, at + 22) for at in CLICKS]
    assert _starts(strategy) == expected
    marked = verified_repair._marked(strategy)
    assert _starts(marked) == _starts(verified_repair._marked(marked)) == expected
    assert [event["start"] for event in marked[verified_repair.MAP_KEY]["events"]] == list(CLICKS)


def test_a_mix_event_becomes_one_event_per_channel_and_only_the_late_one_moves():
    found = _starts(_strategy(-0.5, defect_map=_map(channel=None)))
    assert found == [moved for at in CLICKS for moved in ((0, at), (1, at + 22))]


def _muted(delay_ms):
    """A tape whose 40 ms mute, shared by both channels, the azimuth correction pulled apart; and the mute's map."""
    audio = _tape()
    for start in CLICKS:
        audio[slice(start, start + 3), 0] = audio[slice(start, start + 3), 1]
    mute = slice(2 * RATE, 2 * RATE + 1764)
    audio[mute] = 0
    samples = round(abs(delay_ms) * 44.1)
    late = _delayed(audio if delay_ms > 0 else audio[:, ::-1], samples) if samples else audio
    event = {"type": "dropout", "start": mute.start, "end": mute.stop, "channel": None, "severity": 40.0, "meta": {}}
    return late if delay_ms >= 0 else late[:, ::-1].copy(), event


@pytest.mark.parametrize("mapped", [True, False])
@pytest.mark.parametrize("delay_ms", [0.0, 0.2, 0.5, -0.5, 1.0])
def test_a_shared_mute_is_filled_to_its_edges_on_both_channels(delay_ms, mapped):
    audio, event = _muted(delay_ms)
    document = {**_map(), "events": [event] if mapped else []}
    repaired, kept = verified_repair.repair_array(audio, RATE, verified_repair._map_of(_strategy(delay_ms, defect_map=document)))
    assert kept
    span = slice(event["start"] - 60, event["end"] + 60)
    assert np.all(np.count_nonzero(audio[span] == 0, axis=0) >= 1764)
    # Both edges of each channel's own silence are programme again: before, up to 1 ms of it stayed dead.
    assert np.all(np.count_nonzero(repaired[span] == 0, axis=0) <= 2)


def test_without_a_delay_the_map_the_marked_strategy_and_the_samples_stay_as_they_were():
    document = _map()
    for strategy in (_strategy(0.0, defect_map=document), {"defect_map": document}):
        assert verified_repair._map_of(strategy) is document
        assert verified_repair._marked(strategy)[verified_repair.MAP_KEY] is document
    audio = _tape()
    direct, kept = verified_repair.repair_array(audio, RATE, document)
    mapped, count = verified_repair.repair_array(audio, RATE, verified_repair._map_of(_strategy(0.0, defect_map=document)))
    assert kept == count == 3
    np.testing.assert_array_equal(direct, mapped)


def _stamp(repair):
    return two_pass_stamps.config_digest({"two_pass_verified_repair": repair})


def test_a_repair_cached_by_older_code_is_not_reused(tmp_path, monkeypatch):
    source = tmp_path / "clean.wav"
    source.write_bytes(b"audio")
    current = verified_repair._digest(source, _map())
    on, off = _stamp(True), _stamp(False)
    monkeypatch.setattr(verified_cache, "REVISION", "older")
    assert verified_repair._digest(source, _map()) != current
    assert _stamp(True) != on
    assert _stamp(False) == off
