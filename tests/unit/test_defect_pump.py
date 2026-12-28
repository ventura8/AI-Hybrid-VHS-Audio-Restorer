"""AGC and compander pumping of the defect map (modules/defect_pump.py): recall on a 2:1 compander and an AGC, no
false alarm on reverb tails, sung decays, plain gated speech or clean hiss."""

import numpy as np
import pytest
import soundfile as sf

from modules import defect_map, defect_pump
from tests.unit import pump_audio
from tests.unit.pump_audio import RATE

SEEDS = range(10)
LATE_S = 0.3


def _events(audio):
    return defect_pump.pump_events(audio[:, 0], RATE, 0, (0, len(audio)))


def _hits(events, gates):
    """How many bursts are followed, within `LATE_S` of their end, by a pump event, and how many events follow none."""
    ends = np.array([hi for _lo, hi in gates])
    starts = np.array([event["start"] for event in events], dtype=np.int64)
    near = (starts[:, None] - ends[None, :] >= -0.1 * RATE) & (starts[:, None] - ends[None, :] < LATE_S * RATE)
    return int(np.sum(near.any(axis=0))), int(np.sum(~near.any(axis=1)))


@pytest.mark.parametrize("attack_s", [0.003, 0.01])
def test_a_mistracking_compander_is_found_after_every_burst(attack_s):
    """A 2:1 compander's swell is mapped after every burst, nowhere else, at `LIFT_DB` or more."""
    for seed in SEEDS:
        audio, gates = pump_audio.compander(seed, attack_s=attack_s)
        events = _events(audio)
        assert _hits(events, gates) == (len(gates), 0)
        assert {event["meta"]["direction"] for event in events} == {"swell"}
        assert min(event["severity"] for event in events) >= defect_pump.LIFT_DB


def test_a_breathing_under_the_noise_jnd_is_left_alone():
    """A compander breathing about 1 dB at most, under a noise's intensity JND (realistic-v2's breathing moves its
    pauses 0.23 dB at most), maps no pump."""
    for seed in SEEDS:
        assert not _events(pump_audio.compander(seed, depth=0.08)[0])


def test_an_agc_dip_is_found():
    """An AGC's slow recovery is mapped as a dip after 80 % or more of the bursts, with no stray event."""
    found = total = 0
    for seed in SEEDS:
        audio, gates = pump_audio.agc(seed)
        events = _events(audio)
        hit, stray = _hits(events, gates)
        found, total = found + hit, total + len(gates)
        assert stray == 0
        assert {event["meta"]["direction"] for event in events} <= {"dip"}
    assert found >= 0.8 * total


@pytest.mark.parametrize("seed", SEEDS)
def test_no_pump_on_natural_decays_or_steady_hiss(seed):
    """Reverb tails, a bright reverb, sung decays and plain gated speech over steady hiss read no pump."""
    assert not _events(pump_audio.reverb(seed)[0])
    assert not _events(pump_audio.reverb(seed, bright=True)[0])
    assert not _events(pump_audio.sung(seed)[0])
    rng = np.random.default_rng(seed)
    gates = pump_audio.gates_of(rng, 12.0)
    plain = pump_audio.speech(rng, 12.0, gates) + rng.normal(0.0, pump_audio.HISS, 12 * RATE)
    assert not _events(plain[:, None])


def test_short_or_band_limited_buffers_read_nothing():
    """A buffer under one FFT frame, or a rate that cannot hold the hiss band, reads no pump."""
    assert not defect_pump.pump_events(np.zeros(100), RATE, 0, (0, 100))
    assert not defect_pump.pump_events(np.zeros(RATE), 11025, 0, (0, RATE))


def test_events_outside_the_core_are_left_to_their_block():
    """Only the runs that start inside the core are kept."""
    audio, _gates = pump_audio.compander(1)
    everything = _events(audio)
    first = defect_pump.pump_events(audio[:, 0], RATE, 0, (0, 6 * RATE))
    assert first
    assert len(first) < len(everything)
    assert all(event["start"] < 6 * RATE for event in first)


def test_the_map_carries_pump_events_through_its_blocks(tmp_path, monkeypatch):
    """The map holds one pump per burst on the mono mix, whole or streamed in 4 s blocks."""
    audio, gates = pump_audio.compander(2)
    path = tmp_path / "tape.wav"
    sf.write(str(path), audio, RATE, subtype="FLOAT")
    whole = defect_map.events_of(defect_map.build_defect_map(path, sha="s"), "pump")
    assert len(whole) == len(gates)
    assert all(event["channel"] is None for event in whole)
    monkeypatch.setattr(defect_map, "BLOCK_S", 4.0)
    blocked = defect_map.events_of(defect_map.build_defect_map(path, sha="s"), "pump")
    assert len(blocked) == len(gates)


@pytest.mark.parametrize(
    ("found", "direction"),
    [
        (None, 0),
        ({"lift": 1.5, "spread": 1.0, "slope": 0.3}, 0),
        ({"lift": 6.0, "spread": 4.0, "slope": 0.3}, 0),
        ({"lift": 6.0, "spread": 1.0, "slope": 0.9}, 0),
        ({"lift": 6.0, "spread": 1.0, "slope": 0.05}, 0),
        ({"lift": 6.0, "spread": 1.0, "slope": 0.3}, 1),
        ({"lift": -6.0, "spread": 1.0, "slope": -0.08}, -1),
        ({"lift": -6.0, "spread": 1.0, "slope": 0.08}, 0),
    ],
)
def test_a_window_pumps_only_on_the_lift_the_block_and_the_law(found, direction):
    """Too small a lift, a scattered band (programme reaching it), a slope of programme content (about 1) or of a floor
    that moves on its own (about 0), or a slope against the lift, reads no pump."""
    assert defect_pump.pumps(found) == direction


def test_batch_boundaries_preserve_smoothed_levels(monkeypatch):
    audio = np.random.default_rng(42).normal(size=RATE + 37)
    monkeypatch.setattr(defect_pump, "FFT_BATCH", len(audio))
    expected, hop = defect_pump.band_levels_db(audio, RATE)
    monkeypatch.setattr(defect_pump, "FFT_BATCH", 7)
    actual, step = defect_pump.band_levels_db(audio, RATE)
    assert step == hop
    np.testing.assert_array_equal(actual, expected)
