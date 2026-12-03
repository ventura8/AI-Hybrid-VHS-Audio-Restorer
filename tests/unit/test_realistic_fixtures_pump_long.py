"""The opt-in `pump_long` class and its control (`make_realistic_fixtures_v2.py --pump-long DRAWS`).

A VHS Hi-Fi compander is a 2:1 log compander: a mistracking deck's floor rides half of
every dB the programme moves, so speech 16-24 dB over its pauses lifts it 8-12 dB, and it
recovers in 50-150 ms. Its FM floor wanders under 1.5 dB, not the linear track's 3 dB, and
a 60 s take holds four times the loud passages of a 15 s clip. What has to hold: the law as
drawn, the steady floor on both long classes alone, a stream of their own, and every other
class keeping its bytes.
"""

import sys
from unittest.mock import patch

import numpy as np
import soundfile as sf

from scripts import make_realistic_fixtures_v2 as gen
from scripts import measure_defect_map
from scripts import realistic_defects as defects

RATE = 44100


def _bursts(seconds=8):
    """Loud 1 kHz bursts of 1 s with 1 s of silence between them."""
    time = np.arange(seconds * RATE) / RATE
    gate = (np.floor(time) % 2 == 0).astype(np.float64)
    return (0.3 * gate * np.sin(2 * np.pi * 1000 * time)).astype(np.float32)


def _lifts(seed, margin_db=15.0):
    """(lift in dB over the loud bursts, lift in dB late in the silences) of the pump alone, against the hiss."""
    programme = _bursts()
    noise = np.random.default_rng(1).normal(0.0, 1.0, 4 * RATE).astype(np.float32)
    pump = defects.inject_pump_long(programme, RATE, noise, np.random.default_rng(seed), margin_db) - programme
    hiss = float(np.sqrt(np.mean(programme.astype(np.float64) ** 2))) / 10.0 ** (margin_db / 20.0)
    halves = pump.reshape(-1, RATE)
    loud_start, quiet_start = RATE // 4, int(0.7 * RATE)
    loud, quiet = halves[0::2, loud_start:], halves[1::2, quiet_start:]

    def lift(part):
        return 10.0 * np.log10(1.0 + np.mean(part.astype(np.float64) ** 2) / hiss**2)

    return lift(loud), lift(quiet)


def test_the_pump_lifts_the_hiss_eight_to_twelve_db_and_recovers_in_the_pauses():
    for seed in range(6):
        loud, quiet = _lifts(seed)
        assert 8.0 - 0.5 <= loud <= 12.0 + 0.5
        assert quiet < 0.2


def test_the_law_is_a_two_to_one_companders_with_a_50_to_150_ms_recovery():
    """Half a dB of lift per dB of programme; the release, drawn first, within 50-150 ms; the floor's wobble under 1.5 dB."""
    constants = (defects.PUMP_LONG_SLOPE, defects.PUMP_LONG_LIFT_DB, defects.PUMP_LONG_RELEASE_S, defects.PUMP_LONG_WOBBLE_DB)
    assert constants == (0.5, (8.0, 12.0), (0.05, 0.15), 1.0)
    peaks, spans, releases = np.array([_drawn_law(seed) for seed in range(20)]).T
    assert np.allclose(spans, 2.0 * peaks)
    assert np.all((releases >= 0.05) & (releases <= 0.15))


def _drawn_law(seed):
    """The (peak lift, range, release) `inject_pump_long` hands the compander floor for `seed`."""
    seen = []

    def record(*args):
        seen.append(args[-1])
        return args[0]

    with patch.object(defects, "_compander_floor", record):
        defects.inject_pump_long(np.zeros(RATE, dtype=np.float32), RATE, np.ones(RATE), np.random.default_rng(seed), 15.0)
    return seen[0]


def _old_pump_strong(mono, rate, noise, rng, margin_db):
    """`inject_pump_strong` as v1.5.0 wrote it, before the shared compander floor."""
    envelope = defects._envelope(mono, rate, defects.BREATHING_HISS_RELEASE_S)
    envelope_db = 20.0 * np.log10(envelope / (np.max(envelope) + 1e-12) + 1e-12)
    lift_db = float(rng.uniform(*defects.PUMP_STRONG_LIFT_DB)) * np.clip(1.0 + envelope_db / defects.PUMP_STRONG_RANGE_DB, 0.0, 1.0)
    if len(noise) < len(mono):
        noise = np.tile(noise, int(np.ceil(len(mono) / len(noise))))
    offset = int(rng.integers(0, max(1, len(noise) - len(mono) + 1)))
    hiss_rms = defects._level_of(mono) / (10.0 ** (margin_db / 20.0))
    stop = offset + len(mono)
    extra = noise[offset:stop] / defects._level_of(noise) * hiss_rms * np.sqrt(10.0 ** (lift_db / 10.0) - 1.0)
    return (mono + extra).astype(np.float32)


def test_pump_strong_keeps_its_samples():
    noise = np.random.default_rng(2).normal(0.0, 1.0, RATE).astype(np.float32)
    for seed in range(3):
        new = defects.inject_pump_strong(_bursts(4), RATE, noise, np.random.default_rng(seed), 15.0)
        assert np.array_equal(new, _old_pump_strong(_bursts(4), RATE, noise, np.random.default_rng(seed), 15.0))


def test_only_the_long_classes_take_the_steady_floor():
    assert gen.floor_wobble_db(("pumplong",)) == gen.floor_wobble_db(["tape_noise", "steadyfloor"]) == defects.PUMP_LONG_WOBBLE_DB
    for kind in [(), ("pumpstrong",), ("breathinghiss",), ("recordedwhine", "wowdefect")]:
        assert gen.floor_wobble_db(kind) == defects.NOISE_WOBBLE_DB


def test_degrade_hands_the_class_wobble_to_the_tape_noise():
    seen = []

    def spy(mono, noise, margin, rng=None, wobble_db=0.0):
        seen.append(wobble_db)
        return mono

    programme = (np.zeros(RATE, dtype=np.float32),) * 2
    with patch.object(gen, "inject_tape_noise", spy):
        for kind in [(), ("steadyfloor",)]:
            gen.degrade_with(programme, RATE, np.ones(RATE), 15.0, kind, np.random.default_rng(0))
    assert seen == [defects.NOISE_WOBBLE_DB, defects.PUMP_LONG_WOBBLE_DB]


def test_the_long_programme_is_the_voice_joined_to_length(monkeypatch):
    sources = {"a": np.full(RATE, 0.1), "b": np.full(RATE // 2, 0.2)}
    monkeypatch.setattr(gen, "_load_clean", lambda path: np.column_stack((sources[path], sources[path])))
    monkeypatch.setattr(gen, "_trim_pauses", lambda mono, rate: mono)
    take = gen.long_programme(["a", "b"], 5 * RATE, np.random.default_rng(3))
    assert len(take) == 5 * RATE and set(np.round(np.unique(take), 3)) == {0.1, 0.2}
    assert np.isclose(np.mean(np.isclose(take, 0.2)), 1.0 / 3.0, atol=0.05)


def _voice(path):
    """A synthetic voice: syllables of a gliding tone with pauses between them."""
    seed = len(str(path))
    rng = np.random.default_rng(seed)
    time = np.arange(6 * RATE) / RATE
    gate = (np.sin(2 * np.pi * 1.7 * time + rng.uniform(0, 6)) > 0).astype(np.float64)
    return (0.3 * gate * np.sin(2 * np.pi * (180 + 40 * np.sin(time)) * time)).astype(np.float32)


def _build(tmp_path, monkeypatch, name, pump_long):
    monkeypatch.setattr(gen, "_load_clean", _voice)
    monkeypatch.setattr(gen, "PUMP_LONG_SECONDS", 3.0)
    noise = [np.random.default_rng(5).normal(0.0, 0.01, 3 * RATE).astype(np.float32)]
    options = {"only": True, "pump_wow": 1, "pump_long": pump_long}
    return gen._build([tmp_path / "v_clean.wav"], tmp_path / name, 2 * RATE, 1, noise, [], 4242, 0, False, options)


def test_asking_for_the_long_classes_leaves_the_other_classes_their_bytes(tmp_path, monkeypatch):
    without = _build(tmp_path, monkeypatch, "without", 0)
    with_long = _build(tmp_path, monkeypatch, "with", 2)
    count = len(without)
    assert (with_long[:count], _bytes_of(tmp_path / "with", without)) == (without, _bytes_of(tmp_path / "without", without))
    assert _shape_of(tmp_path / "with", with_long[count:]) == (LONG_NAMES, LONG_KINDS, 3 * RATE)


def _shape_of(folder, extra):
    """The long records' names, the first pair's defects and the first take's length in frames."""
    names = [record["name"] for record in extra]
    kinds = [record["defects"] for record in extra[:2]]
    return names, kinds, sf.info(str(folder / extra[0]["degraded"])).frames


LONG_KINDS = [["tape_noise", "pumplong"], ["tape_noise", "steadyfloor"]]


LONG_NAMES = ["long00_pump_long_m15", "long00_pump_long_control_m15", "long01_pump_long_m15", "long01_pump_long_control_m15"]


def _bytes_of(folder, records):
    """Every file of `records` in `folder`, as its samples' bytes: the header's PEAK chunk carries the write time."""
    return [_samples(folder / record[key]) for record in records for key in ("clean", "target", "degraded")]


def _samples(path):
    return sf.read(str(path), dtype="float32")[0].tobytes()


def test_the_long_classes_draw_on_seed_plus_six(monkeypatch):
    seen = []
    monkeypatch.setattr(gen, "long_programme", lambda paths, frames, rng: seen.append(int(rng.integers(1 << 30))) or np.zeros(frames))
    monkeypatch.setattr(gen, "_class_fixture", lambda *args: {})
    gen._pump_long_records([], None, [], [], 4242, 3, 1)
    assert seen == [int(np.random.default_rng([4248, 3]).integers(1 << 30))]
    assert not gen._pump_long_of([], None, [], [], (4242, 0, {}))


def test_the_cli_asks_for_none_by_default_and_counts_the_draws():
    with patch.object(sys, "argv", ["gen"]):
        assert gen._parse_args().pump_long == 0
    with patch.object(sys, "argv", ["gen", "--pump-long", "8"]):
        assert gen._parse_args().pump_long == 8


def test_the_recall_script_counts_the_class_as_a_pump_and_the_control_as_a_negative():
    assert "pumplong" in measure_defect_map.LABELS["pump"]
    assert measure_defect_map.pump_class({"tape_noise", "pumplong"}) == "pumplong"
    assert measure_defect_map.pump_class({"tape_noise", "steadyfloor"}) == "steadyfloor"
