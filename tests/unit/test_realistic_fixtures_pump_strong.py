"""The opt-in `pump_strong` class: a pump past the tape noise's own wobble.

`breathing_hiss` lifts the hiss 3-6 dB, no more than the tape noise's own 3 dB slow wobble
over a 15 s clip, so no reader can separate it. `pump_strong` lifts it 6-10 dB, a 2:1
compander's floor moving half the programme's 12-20 dB swing (IEC 60774-2). What has to
hold: the lift as drawn, a stream of its own that leaves every other class its samples, and
the recall script counting it as a pump, per class.
"""

import numpy as np

from scripts import make_realistic_fixtures_v2 as gen
from scripts import measure_defect_map
from scripts import realistic_defects as defects

RATE = 44100


def _speech_like(seconds=6):
    """Loud 1 kHz bursts of 0.5 s with 0.5 s of silence between them."""
    time = np.arange(seconds * RATE) / RATE
    gate = (np.floor(time * 2) % 2 == 0).astype(np.float64)
    return (0.3 * gate * np.sin(2 * np.pi * 1000 * time)).astype(np.float32)


def _floor_lift(seed, margin_db=15.0):
    """(lift in dB over the loud bursts, lift in dB over the late silences) of the pump alone, against the hiss."""
    programme = _speech_like()
    noise = np.random.default_rng(1).normal(0.0, 1.0, 4 * RATE).astype(np.float32)
    pump = defects.inject_pump_strong(programme, RATE, noise, np.random.default_rng(seed), margin_db) - programme
    hiss = float(np.sqrt(np.mean(programme.astype(np.float64) ** 2))) / 10.0 ** (margin_db / 20.0)
    bursts = pump.reshape(-1, RATE // 2)
    loud_start, quiet_start = RATE // 8, RATE // 4
    loud, quiet = bursts[0::2, loud_start:], bursts[1::2, quiet_start:]

    def lift(part):
        return 10.0 * np.log10(1.0 + np.mean(part.astype(np.float64) ** 2) / hiss**2)

    return lift(loud), lift(quiet)


def test_the_pump_lifts_the_hiss_six_to_ten_db_under_the_programme_and_none_after_it():
    """Under the loud bursts the floor stands 6-10 dB over the hiss; a quarter-second into the silence it is back."""
    for seed in range(5):
        loud, quiet = _floor_lift(seed)
        assert 6.0 - 0.5 <= loud <= 10.0 + 0.5
        assert quiet < 0.2


def test_the_lift_clears_the_tape_noises_wobble_and_follows_a_two_to_one_compander():
    """The smallest lift is twice the 3 dB wobble; at most 0.5 dB of lift per dB of programme, a 2:1 compander's."""
    assert defects.PUMP_STRONG_LIFT_DB[0] >= 2 * 3.0
    assert defects.PUMP_STRONG_LIFT_DB[1] / defects.PUMP_STRONG_RANGE_DB <= 0.5


def test_the_class_is_its_own_entry_and_injector():
    order = [name for name, _inject in gen.TAPE_FAULTS]
    assert gen.PUMP_STRONG_CLASSES == {"pump_strong": ("pumpstrong",)}
    assert "pump_strong" not in gen.PUMP_WOW_CLASSES
    assert "pumpstrong" in order


def _recorder(seen):
    def record(*args):
        seen.append((args[-1], int(args[5].integers(1 << 30))))
        return []

    return record


def test_the_class_draws_on_a_stream_the_other_pump_classes_do_not_share(tmp_path, monkeypatch):
    """The pump and wow classes keep seed + 4; `pump_strong` takes seed + 5, so adding it moves none of their samples."""
    seen = []
    monkeypatch.setattr(gen, "_build_pump_wow", lambda *args: _recorder(seen)(*args))
    gen._pump_wow_records([], tmp_path, RATE, [np.zeros(RATE)], [], 4242, 0, {"pump_wow": 1})
    assert [entry[0] for entry in seen] == [1, gen.PUMP_STRONG_CLASSES]
    assert seen[0][1] == int(np.random.default_rng([4246, 0]).integers(1 << 30))
    assert seen[1][1] == int(np.random.default_rng([4247, 0]).integers(1 << 30))


def test_the_recall_script_counts_the_class_as_a_pump_and_tallies_it_apart():
    assert "pumpstrong" in measure_defect_map.LABELS["pump"]
    assert measure_defect_map.pump_class({"tape_noise", "pumpstrong"}) == "pumpstrong"
    assert measure_defect_map.pump_class({"tape_noise", "recordedwhine", "wowdefect"}) == "recordedwhine+wowdefect"
    assert measure_defect_map.pump_class({"tape_noise"}) == "tape_noise"
