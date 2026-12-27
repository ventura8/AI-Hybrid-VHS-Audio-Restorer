"""Pass 1's scenes (`modules/vhs_segments.py`): cut where the VHS noise, damage or programme changes."""

import json

import numpy as np
import pytest
import soundfile as sf

from modules import vhs_analysis as va
from modules import vhs_segments as vs

RATE = 22050


def _speech(seconds, rng):
    t = np.arange(int(seconds * RATE)) / RATE
    envelope = np.maximum(0.0, np.sin(2 * np.pi * 2.5 * t + rng.uniform(0, 6)))
    phase = 2 * np.pi * np.cumsum(150 + 30 * np.sin(2 * np.pi * 0.7 * t)) / RATE
    return 0.15 * envelope * sum(np.sin(k * phase) / k for k in range(1, 10))


def _analysis(tmp_path, mono, name="tape.wav"):
    sf.write(str(tmp_path / name), np.stack([mono, mono], axis=1).astype(np.float32), RATE, subtype="FLOAT")
    return va.read(tmp_path / name)


def _joined(seed, seconds=20):
    rng = np.random.default_rng(seed)
    n = seconds * RATE
    hum = 0.02 * np.sin(2 * np.pi * 50 * np.arange(n) / RATE)
    return np.concatenate(
        [
            _speech(seconds, rng) + 0.001 * rng.standard_normal(n),
            _speech(seconds, rng) + 0.03 * rng.standard_normal(n) + hum,
        ]
    )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_new_recording_is_cut_near_its_seam(tmp_path, seed):
    segmentation = vs.segment(_analysis(tmp_path, _joined(seed)))
    assert [scene.reason for scene in segmentation.scenes] == [vs.START, vs.RECORDING]
    assert segmentation.scenes[1].start / RATE == pytest.approx(20.0, abs=1.5)
    assert segmentation.scenes[0].cluster != segmentation.scenes[1].cluster
    assert segmentation.scenes[1].readings["hum_db"] >= vs.HUM_PRESENT_DB


@pytest.mark.parametrize("seed", range(10))
def test_steady_hiss_never_cuts(tmp_path, seed):
    rng = np.random.default_rng(100 + seed)
    segmentation = vs.segment(_analysis(tmp_path, _speech(40, rng) + 0.005 * rng.standard_normal(40 * RATE)))
    assert len(segmentation.scenes) == 1
    assert segmentation.scenes[0].start == 0


def test_the_same_recording_returning_joins_its_cluster(tmp_path):
    rng = np.random.default_rng(7)
    n = 15 * RATE
    clean = [_speech(15, rng) + 0.001 * rng.standard_normal(n) for _ in range(2)]
    noisy = _speech(15, rng) + 0.03 * rng.standard_normal(n)
    scenes = vs.segment(_analysis(tmp_path, np.concatenate([clean[0], noisy, clean[1]]))).scenes
    assert len(scenes) == 3
    assert scenes[0].cluster == scenes[2].cluster != scenes[1].cluster


def test_a_crackly_stretch_is_a_damage_scene_and_a_short_burst_an_event(tmp_path):
    segmentation = vs.segment(_analysis(tmp_path, _crackly_tape()), event_max_s=2.0)
    reasons = [scene.reason for scene in segmentation.scenes]
    assert vs.DAMAGE in reasons
    _assert_crackle_starts_near_12_s(segmentation)
    _assert_click_burst_event_near_30_s(segmentation)


def _crackly_tape():
    """36 s of speech: clicks every 1/8 s over 12-24 s, and a half-second click burst at 30 s."""
    rng = np.random.default_rng(9)
    data = _speech(36, rng) + 0.003 * rng.standard_normal(36 * RATE)
    for start in range(12 * RATE, 24 * RATE, RATE // 8):
        data[start] += 0.7
    for start in range(30 * RATE, 30 * RATE + RATE // 2, RATE // 40):
        data[start] += 0.7
    return data


def _crackly_scenes(segmentation):
    """The scenes that read as crackle."""
    return [scene for scene in segmentation.scenes if scene.damage["crackle"]]


def _assert_crackle_starts_near_12_s(segmentation):
    """A crackle scene exists, and the first one starts within 2 s of the crackle."""
    crackly = _crackly_scenes(segmentation)
    assert crackly
    assert all(10.0 <= scene.start / RATE <= 14.0 for scene in crackly[:1])


def _assert_click_burst_event_near_30_s(segmentation):
    """The short click burst is an event near 30 s."""
    assert any(event["kind"] == "clicks" and 29 * RATE <= event["start"] <= 31 * RATE for event in segmentation.events)


def test_a_dropout_is_an_event_but_a_pause_is_not(tmp_path):
    rng = np.random.default_rng(4)
    data = _speech(10, rng) + 0.01 * rng.standard_normal(10 * RATE)
    data[slice(5 * RATE, 5 * RATE + RATE // 2)] *= 0.001
    analysis = _analysis(tmp_path, data)
    kinds = [(event["kind"], event["start"] // RATE) for event in vs.events(analysis, 2.0)]
    assert ("dropout", 5) in kinds
    assert not any(kind == "dropout" for kind, second in kinds if second != 5)


def test_merge_transitions_joins_a_short_ramp_to_its_closer_neighbour():
    x = np.concatenate([np.zeros(100), np.full(5, 3.5), np.full(100, 4.0)])[:, None]
    assert vs.merge_transitions([(100, vs.RECORDING), (105, vs.RECORDING)], x, 30) == [(100, vs.RECORDING)]
    assert vs.merge_transitions([(10, vs.RECORDING)], x, 30) == []
    assert vs.merge_transitions([(195, vs.RECORDING)], x, 30) == []
    assert vs.merge_transitions([(100, vs.DAMAGE), (105, vs.DAMAGE)], x, 30) == [(100, vs.DAMAGE), (105, vs.DAMAGE)]


def test_split_stops_below_a_unit_and_under_the_penalty():
    x = np.concatenate([np.zeros(50), np.full(50, 0.5)])[:, None]
    cuts = []
    vs._split(x, 0, (["floor"], 5, 1.0), cuts)
    assert cuts == []
    vs._split(np.concatenate([np.zeros(50), np.full(50, 2.0)])[:, None], 0, (["floor"], 5, 1e9), cuts)
    assert cuts == []
    assert vs._best_split(np.zeros((6, 1)), 5) is None


def test_empty_and_one_row_tapes():
    empty = va.Analysis(RATE, 2205, 2, np.zeros(0), {})
    assert vs.segment(empty).scenes == []
    assert vs.change_points(va.Analysis(RATE, 2205, 2, np.array([1000.0]), _one_row())) == []


def _one_row():
    return {
        "floor_db": np.zeros((1, 1)),
        "level_db": np.zeros(1),
        "hum_db": np.zeros(1),
        "hum_hz": np.full(1, 50.0),
        "whistle_db": np.zeros(1),
        "clicks": np.zeros(1),
        "clip": np.zeros(1),
        "balance_db": np.zeros(1),
        "corr": np.ones(1),
        "route": np.ones(1),
    }


def test_the_segmentation_writes_json_and_seconds(tmp_path):
    segmentation = vs.segment(_analysis(tmp_path, _joined(0, 10)))
    document = json.loads(segmentation.to_json())
    assert document["rate"] == RATE
    assert len(document["scenes"]) == len(segmentation.scenes)
    assert segmentation.scenes[0].seconds(RATE)[0] == 0.0


def test_signature_reads_the_channel_state():
    scene = vs.Scene(
        0, 1, vs.START, readings={"floor_db": [0.0], "hum_db": 0.0, "hum_hz": 50.0, "whistle_db": 0.0, "corr": -0.8, "balance_db": 0.0}
    )
    assert vs._signature(scene)[1][2] == "inverted"
    scene.readings.update(corr=1.0, balance_db=6.0)
    assert vs._signature(scene)[1][2] == "imbalanced"


def _rows(route, floor):
    """Rows of a synthetic tape (100 ms each): the given route and 3-8 kHz / 8 kHz+ hiss floors, nothing else."""
    n = len(route)
    rows = {name: np.zeros(n) for name in ("level_db", "hum_db", "whistle_db", "clicks", "clip", "balance_db")}
    rows.update(floor_db=np.stack([floor, floor], axis=1), hum_hz=np.full(n, 50.0), corr=np.ones(n), route=np.asarray(route, float))
    return va.Analysis(RATE, 2205, 2, np.array([4000.0, 10000.0]), rows)


def _routes(*spans):
    """Route indices per row from `(route name, seconds)` spans."""
    return np.concatenate([np.full(int(seconds * 10), va.ROUTES.index(name)) for name, seconds in spans])


def test_a_route_wobble_in_a_short_clip_stays_one_scene():
    analysis = _rows(_routes(("speech", 6), ("mixed", 9)), np.full(150, -60.0))
    assert vs.change_points(analysis) == []


def test_slow_floor_drift_stays_one_scene():
    analysis = _rows(_routes(("speech", 15)), np.linspace(-60.0, -54.0, 150))
    assert vs.change_points(analysis) == []


def test_a_programme_change_needs_long_scenes_on_both_sides():
    long_sides = vs.change_points(_rows(_routes(("speech", 25), ("music", 25)), np.full(500, -60.0)))
    assert [kind for _row, kind in long_sides] == [vs.PROGRAMME]
    assert long_sides[0][0] == pytest.approx(250, abs=10)
    assert vs.change_points(_rows(_routes(("speech", 10), ("music", 40)), np.full(500, -60.0))) == []


def test_local_step_reads_medians_beside_the_row():
    track = np.concatenate([np.zeros(30), np.full(30, 2.0)])[:, None]
    assert vs._local_step(track, 30, 20, 3)[0] == 2.0
    assert vs._local_step(track, 0, 20, 3)[0] == 0.0
