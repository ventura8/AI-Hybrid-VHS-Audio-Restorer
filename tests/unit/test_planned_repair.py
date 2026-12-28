"""Damaged dropouts (`verified_dropouts`), their joins (`verified_joins`) and the planned hiss versions' base."""

import json

import numpy as np
import pytest
import soundfile as sf

from modules import (
    config,
    planned_hiss,
    planned_repair,
    two_pass_cathar_auto,
    two_pass_maps,
    two_pass_presets,
    verified_dropouts,
    verified_evidence,
    verified_joins,
    verified_repair,
)

RATE = 44100
SECONDS = 6
HOLE = (3 * RATE, 3 * RATE + 800)


def _programme(channels=2):
    """A steady voiced tone with a little noise."""
    time = np.arange(SECONDS * RATE) / RATE
    voice = sum(np.sin(2 * np.pi * 140 * k * time + k) / k for k in range(1, 12))
    noise = np.random.default_rng(5).standard_normal(len(time)) * 0.0005
    return np.repeat((0.08 * voice + noise)[:, None], channels, axis=1).astype(np.float32)


def _event(start=HOLE[0], end=HOLE[1], **more):
    return {"type": "dropout", "start": start, "end": end, "channel": None, "severity": 1.0, "meta": {"floor_db": -30.0}, **more}


def _with_hole(gain, ramp=0):
    """The programme at `gain` over the hole, faded over `ramp` samples before and after it."""
    level = np.ones(SECONDS * RATE, dtype=np.float32)
    level[slice(*HOLE)] = gain
    if ramp:
        slope = np.linspace(1, gain, ramp, dtype=np.float32)
        level[slice(HOLE[0] - ramp, HOLE[0])], level[slice(HOLE[1], HOLE[1] + ramp)] = slope, slope[::-1]
    return _programme() * level[:, None]


@pytest.mark.parametrize("gain, ramp, want", [(0.03, 0, True), (0.0, 0, True), (0.03, 4000, False), (0.5, 0, False)])
def test_only_a_hole_that_opens_and_closes_at_once_is_damage(gain, ramp, want):
    assert verified_dropouts.damaged(_event(), _with_hole(gain, ramp), RATE) is want


def test_a_mute_between_quiet_live_sides_is_damage():
    audio = _with_hole(0.0) * np.float32(0.002)
    audio[slice(HOLE[0], HOLE[0] + 20)] = 1e-6
    assert verified_dropouts.damaged(_event(), audio, RATE)


@pytest.mark.parametrize("silent", [slice(0, HOLE[1]), slice(HOLE[0], None)])
def test_silence_outside_the_recording_is_no_damage(silent):
    audio = _programme()
    audio[silent] = 0
    start, stop = silent.start, silent.stop or len(audio)
    assert not verified_dropouts.damaged(_event(start, stop), audio, RATE)
    assert not verified_dropouts.damaged(_event(max(start, 5), min(stop, len(audio) - 5)), audio, RATE)


def test_the_events_own_channel_is_read():
    audio = _with_hole(0.0)
    audio[:, 1] = _programme()[:, 1]
    assert verified_dropouts.damaged(_event(channel=0), audio, RATE)
    assert not verified_dropouts.damaged(_event(channel=1), audio, RATE)


def test_a_gradual_dropout_is_never_repaired():
    audio = _with_hole(0.03, 4000)
    repaired, kept = verified_repair.repair_array(audio, RATE, {"version": 2, "sample_rate": RATE, "events": [_event()]})
    assert kept == 0
    assert np.array_equal(repaired, audio)


def test_damage_the_source_proved_needs_no_second_proof():
    held = _event(meta={verified_dropouts.PROVEN: True})
    assert verified_evidence._supported(held, _with_hole(0.5), RATE)
    assert not verified_evidence._supported(_event(), _with_hole(0.5), RATE)


def test_a_join_solved_again_loses_its_step_and_moves_nothing_outside():
    audio = _programme(1)
    audio[slice(*HOLE)] += np.float32(0.03)
    trials = list(verified_joins.trials(audio, _event()))
    assert len(trials) == len(verified_joins.WIDTHS) * len(verified_joins.EDGES)
    both = trials[2][:, 0]
    assert abs(both[HOLE[1]] - both[HOLE[1] - 1]) < 0.02 < abs(audio[HOLE[1], 0] - audio[HOLE[1] - 1, 0])
    for outside in (slice(0, HOLE[0]), slice(HOLE[1], None)):
        assert np.array_equal(both[outside], audio[outside, 0])


def test_a_short_hole_keeps_some_of_its_fill():
    tried = list(verified_joins.trials(_programme(1), _event(end=HOLE[0] + 20)))
    assert len(tried) == 5


@pytest.fixture(name="tape")
def _tape(tmp_path):
    """`(source, safe version, two-pass folder)` with pass 1's map: one damaged dropout and one gradual."""
    folder = tmp_path / "work" / "two_pass"
    folder.mkdir(parents=True)
    source = _with_hole(0.0)
    fade = slice(RATE, RATE + 4000)
    source[fade] *= np.hanning(4000)[::-1, None] * -0.97 + 1
    sf.write(folder / "source.wav", source, RATE, subtype="FLOAT")
    safe = np.concatenate([np.zeros((50, 2), dtype=np.float32), source[:-50]])
    sf.write(folder / "safe.wav", safe, RATE, subtype="FLOAT")
    events = [_event(RATE + 1500, RATE + 2500), _event(), {**_event(), "type": "click"}]
    (folder.parent / "defect_map.json").write_text(json.dumps({"version": 2, "sample_rate": RATE, "events": events}), encoding="utf-8")
    return folder / "source.wav", folder / "safe.wav", folder


def test_the_base_fills_the_damaged_dropout_only(tape):
    source, safe, folder = tape
    found = planned_repair.damaged_dropouts(source, folder)
    assert [event["start"] for event in found["events"]] == [HOLE[0]]
    base, held = sf.read(planned_repair.base(safe, found, 50, folder))[0], sf.read(safe)[0]
    span = slice(HOLE[0] + 50, HOLE[1] + 50)
    changed = np.flatnonzero(np.any(base != held, axis=1))
    assert (bool(len(changed)), (changed[0] >= span.start)) == (True, True)
    assert changed[-1] < span.stop
    assert np.mean(base[span] ** 2) > 0.3 * np.mean(held[slice(span.start - 800, span.start)] ** 2)


def test_a_tape_without_damage_keeps_the_safe_version(tape, monkeypatch):
    source, safe, folder = tape
    assert planned_repair.base(safe, None, 0, folder) == safe
    assert planned_repair.stamp(None) is None
    monkeypatch.setattr(verified_repair, "repair_array", lambda audio, _rate, _found: (audio, 0))
    assert planned_repair.base(safe, planned_repair.damaged_dropouts(source, folder), 50, folder) == safe
    monkeypatch.setattr(two_pass_maps, "tape_warp", lambda _folder: "warp")
    assert planned_repair.damaged_dropouts(source, folder) is None


def test_the_planned_versions_are_cut_from_the_repaired_base(tape):
    source, safe, folder = tape
    before = safe.read_bytes()
    found = planned_hiss.render(source, safe, folder / planned_hiss.FOLDER, ("planned_hiss_light",))
    span = slice(HOLE[0] + 50, HOLE[1] + 50)
    assert np.any(sf.read(found["planned_hiss_light"])[0][span])
    assert not np.any(sf.read(safe)[0][span])
    assert safe.read_bytes() == before


def test_planned_hiss_requests_the_defect_map_even_with_defect_gate_off(monkeypatch):
    monkeypatch.setattr(config, "TWO_PASS_GATE_DEFECTS", False)
    monkeypatch.setattr(config, "TWO_PASS_REGION_SELECT", True)
    monkeypatch.setattr(config, "TWO_PASS_WOW_CORRECT", False)
    monkeypatch.setattr(config, "TWO_PASS_PRESETS", two_pass_presets.default_presets())
    monkeypatch.setattr(config, "TWO_PASS_REGION_CANDIDATES", ["planned_hiss_light", "planned_apl"])
    with two_pass_cathar_auto.running("auto_pure_linear"):
        assert two_pass_maps._map_wanted() is True


@pytest.mark.parametrize(
    ("region_select", "wow", "candidates"),
    [(False, False, ["planned_hiss"]), (True, True, ["planned_hiss"]), (True, False, ["planned_apl"])],
)
def test_planned_hiss_map_request_stays_off_when_unused(monkeypatch, region_select, wow, candidates):
    monkeypatch.setattr(config, "TWO_PASS_GATE_DEFECTS", False)
    monkeypatch.setattr(config, "TWO_PASS_REGION_SELECT", region_select)
    monkeypatch.setattr(config, "TWO_PASS_WOW_CORRECT", wow)
    monkeypatch.setattr(config, "TWO_PASS_PRESETS", two_pass_presets.default_presets())
    monkeypatch.setattr(config, "TWO_PASS_REGION_CANDIDATES", candidates)
    with two_pass_cathar_auto.running("auto_pure_linear"):
        assert two_pass_maps._map_wanted() is False
