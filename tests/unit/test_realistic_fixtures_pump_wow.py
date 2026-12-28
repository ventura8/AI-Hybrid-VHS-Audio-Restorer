"""The opt-in pump and wow fixture classes (`make_realistic_fixtures_v2.py --wow-pump-classes`).

The default set cannot test two detectors: its breathing swells 30 dB under the programme,
13-17 dB under the tape hiss, and its transport wow is a healthy deck's 0.35 % RMS, under
the defect map's 0.6 %. `breathing_hiss` lifts the hiss itself 3-6 dB under the loudest
programme, `wow_defect` warps at 0.8-1.2 % RMS and `wow_healthy` at 0.2-0.4 %, each wow
class over a whine recorded before the warp. What has to hold: the levels as drawn, the
order, a stream of their own, and a default set that keeps its bytes.
"""

import sys
from unittest.mock import patch

import numpy as np
import soundfile as sf

from modules import defect_spans
from scripts import make_realistic_fixtures_v2 as gen
from scripts import measure_defect_map
from scripts import realistic_defects as defects

RATE = 44100


def test_the_default_warp_keeps_its_samples():
    """`inject_wow_and_flutter` with no depths is the flutter classes' warp, sample for sample."""
    tone = np.sin(2 * np.pi * 440 * np.arange(2 * RATE) / RATE).astype(np.float32)
    explicit = defects.inject_wow_and_flutter(tone, RATE, defects.WOW_DEPTH, defects.FLUTTER_DEPTH)
    assert np.array_equal(defects.inject_wow_and_flutter(tone, RATE), explicit)


def _rms_percent(rms_range, seeds=range(50)):
    """The RMS speed deviation in % of a sine wow at each drawn peak depth."""
    return [100.0 * gen._wow_peak(np.random.default_rng(seed), rms_range) / np.sqrt(2.0) for seed in seeds]


def test_the_wow_classes_straddle_the_defect_maps_threshold():
    """`wow_defect` reads 0.8-1.2 % RMS, past the map's 0.6 %; `wow_healthy` 0.2-0.4 %, inside a healthy deck's."""
    threshold = defect_spans.WOW_DECK_PERCENT * defect_spans.WOW_MARGIN
    defect, healthy = _rms_percent(defects.WOW_DEFECT_RMS), _rms_percent(defects.WOW_HEALTHY_RMS)
    assert (min(defect) >= 0.8, max(defect) <= 1.2, min(defect) > threshold) == (True, True, True)
    assert (min(healthy) >= 0.2, max(healthy) <= 0.4, max(healthy) < threshold) == (True, True, True)


def test_the_flutter_classes_wow_is_a_healthy_decks():
    """The default transport classes' wow, 0.5 % peak, is 0.35 % RMS: under the map's threshold."""
    assert 100.0 * defects.WOW_DEPTH / np.sqrt(2.0) < defect_spans.WOW_DECK_PERCENT * defect_spans.WOW_MARGIN


def test_the_whine_goes_on_before_the_warp():
    """Every wow class carries a recorded whine, applied ahead of its warp, so the whine carries the wow."""
    order = [name for name, _inject in gen.TAPE_FAULTS]
    assert gen.PUMP_WOW_CLASSES["wow_defect"] == ("recordedwhine", "wowdefect")
    assert gen.PUMP_WOW_CLASSES["wow_healthy"] == ("recordedwhine", "wowhealthy")
    assert order.index("recordedwhine") < min(order.index("wowdefect"), order.index("wowhealthy"))


def _speech_like(seconds=6):
    """Loud 1 kHz bursts of 0.5 s with 0.5 s of silence between them."""
    time = np.arange(seconds * RATE) / RATE
    gate = (np.floor(time * 2) % 2 == 0).astype(np.float64)
    return (0.3 * gate * np.sin(2 * np.pi * 1000 * time)).astype(np.float32)


def _floor_lift(margin_db=15.0, seed=3):
    """(lift in dB over the loud bursts, lift in dB over the late silences) of the breath alone, against the hiss."""
    programme = _speech_like()
    noise = np.random.default_rng(1).normal(0.0, 1.0, 4 * RATE).astype(np.float32)
    breath = defects.inject_breathing_hiss(programme, RATE, noise, np.random.default_rng(seed), margin_db) - programme
    hiss = float(np.sqrt(np.mean(programme.astype(np.float64) ** 2))) / 10.0 ** (margin_db / 20.0)
    bursts = breath.reshape(-1, RATE // 2)
    settled, recovered = RATE // 8, RATE // 4
    loud, quiet = bursts[0::2, settled:], bursts[1::2, recovered:]

    def lift(part):
        return 10.0 * np.log10(1.0 + np.mean(part.astype(np.float64) ** 2) / hiss**2)

    return lift(loud), lift(quiet)


def test_the_breath_lifts_the_hiss_three_to_six_db_under_the_programme_and_none_after_it():
    """Under the loud bursts the floor stands 3-6 dB over the hiss; a quarter-second into the silence it is back."""
    for seed in range(5):
        loud, quiet = _floor_lift(seed=seed)
        assert 3.0 - 0.5 <= loud <= 6.0 + 0.5
        assert quiet < 0.2


def _clean_segment(*_args):
    yield "en_voice", 0, (0.2 * np.sin(2 * np.pi * 180 * np.arange(2 * RATE) / RATE)).astype(np.float32)


def _passthrough(programme, _rate, _noise, _margin, carried, _rng, *_rest):
    reference, target = programme
    return reference, target, reference + 0.01 * len(carried)


def _sorted_field(records, key):
    return sorted(record[key] for record in records)


def test_each_draw_writes_its_own_triple(tmp_path):
    """Two draws of three classes write six fixtures, each named by its class and draw, with the files moved to match."""
    noise = [np.zeros(RATE, dtype=np.float32)]
    with (
        patch.object(gen, "_clean_segments", _clean_segment),
        patch.object(gen, "condition_programme", lambda segment, *_a, **_k: (segment, segment)),
        patch.object(gen, "degrade_with", _passthrough),
    ):
        records = gen._build_pump_wow([], tmp_path, 2 * RATE, noise, [], np.random.default_rng(7), segments=2)
    names, written = _sorted_field(records, "name"), _sorted_field(records, "degraded")
    assert (names[0], len(names)) == ("en_voice00_breathing_hiss_m15_d00", 6)
    assert written == [name + "_vhs.wav" for name in names]
    assert written == sorted(path.name for path in tmp_path.glob("*_vhs.wav"))
    assert sf.info(str(tmp_path / written[0])).frames == 2 * RATE


def _recorder(seen, name):
    def record(*args):
        rng = args[5] if name == "_build_pump_wow" else args[-1]
        seen.setdefault(name, []).append(int(rng.integers(1 << 30)))
        return [name]

    return record


def _record_builders(monkeypatch):
    seen = {}
    for name in ("_build_speech_led", "_build_music_led", "_build_defect_classes", "_build_digital_mute", "_build_pump_wow"):
        monkeypatch.setattr(gen, name, _recorder(seen, name))
    return seen


def test_the_classes_are_opt_in_and_draw_on_a_stream_of_their_own(tmp_path, monkeypatch):
    """Off by default; on, a stream seeded by the voice and shared with no other builder; `only` builds them alone."""
    seen = _record_builders(monkeypatch)
    gen._build([], tmp_path, RATE, 1, [np.zeros(RATE)], [], 4242, 0)
    assert "_build_pump_wow" not in seen
    gen._build([], tmp_path, RATE, 1, [np.zeros(RATE)], [], 4242, 0, False, {"pump_wow": 2})
    gen._build([], tmp_path, RATE, 1, [np.zeros(RATE)], [], 4242, 1, False, {"pump_wow": 2})
    own = seen.pop("_build_pump_wow")
    assert len(set(own)) == 4
    assert own[0] not in {draws[1] for draws in seen.values()}
    assert gen._build([], tmp_path, RATE, 1, [np.zeros(RATE)], [], 4242, 0, False, {"pump_wow": 1, "only": True}) == ["_build_pump_wow"] * 2


def test_the_flags_parse_off_by_default():
    with patch.object(sys, "argv", ["make_realistic_fixtures_v2.py", "--wow-pump-classes", "3", "--only-wow-pump-classes"]):
        args = gen._parse_args()
        assert (args.wow_pump_classes, args.only_wow_pump_classes) == (3, True)
    with patch.object(sys, "argv", ["make_realistic_fixtures_v2.py"]):
        args = gen._parse_args()
        assert (args.wow_pump_classes, args.only_wow_pump_classes) == (0, False)


def test_the_recall_script_labels_the_new_classes():
    """`breathing_hiss` counts as a pump and `wow_defect` as wow; `wow_healthy` counts as no wow."""
    labels = measure_defect_map.LABELS
    assert "breathinghiss" in labels["pump"]
    assert "wowdefect" in labels["wow"]
    assert not any("wowhealthy" in kinds for kinds in labels.values())
