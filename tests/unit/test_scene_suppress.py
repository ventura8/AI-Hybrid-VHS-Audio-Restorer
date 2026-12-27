"""`two_pass_scene_suppress`: the reference suppressor held off the scenes its print does not fit."""

import json

import numpy as np
import pytest
import soundfile as sf

from modules import analysis_timeline, config, reference_suppress, scene_suppress, spectral_suppress, two_pass_maps, two_pass_presets
from modules.analysis_timeline import TapeScene

RATE = 16000
SETTINGS = {"noise_bias": 1.0, "gain_floor_db": -20.0, "dd_alpha": 0.96}


class _Timeline:
    """Pass 1's scenes on a render that is the whole tape."""

    def __init__(self, scenes):
        self.scenes = tuple(scenes)

    def tape_samples(self, seconds):
        """The tape sample of each render time."""
        return np.asarray(seconds) * RATE


def _bursts(seconds, level, seed, bed=0.0):
    """White hiss, `level` of band noise gated 0.6 s on and 0.9 s off, and `bed` of it all the time."""
    rng = np.random.default_rng(seed)
    count = int(seconds * RATE)
    voice = np.convolve(rng.standard_normal(count), np.ones(6) / 6.0, mode="same")
    gate = (np.arange(count) / RATE % 1.5) < 0.6
    return 0.001 * rng.standard_normal(count) + voice * (level * gate + bed)


@pytest.fixture(name="tape")
def _tape(tmp_path):
    """20 s of clear speech, 20 s of a steady bed soft over the hiss, 20 s of speech."""
    parts = [_bursts(20, 0.2, 1), _bursts(20, 0.0, 2, bed=0.008), _bursts(20, 0.2, 3)]
    path = tmp_path / "tape.wav"
    data = np.concatenate(parts).astype(np.float32)
    sf.write(str(path), np.stack([data, data], axis=1), RATE, subtype="FLOAT")
    return path


def _scenes(bed_route="mixed"):
    return [TapeScene(0.0, 0, "speech"), TapeScene(20.0 * RATE, 1, bed_route), TapeScene(40.0 * RATE, 0, "speech")]


def _noise(path):
    return spectral_suppress.reference_noise(path)[0]


def test_only_the_cluster_no_print_fits_is_refused(tape):
    weights = scene_suppress.frame_weights(tape, _noise(tape), _Timeline(_scenes()))
    seconds = np.arange(len(weights)) * scene_suppress.HOP / RATE
    assert np.all(weights[(seconds > 21) & (seconds < 39)] == 0.0)
    assert np.all(weights[(seconds < 19) | (seconds > 41)] == 1.0)
    ramp = weights[(seconds > 19.7) & (seconds < 20.3)]
    assert np.all(np.diff(ramp) <= 1e-12)
    assert np.any((ramp > 0.0) & (ramp < 1.0))


@pytest.mark.parametrize("scenes", [_scenes("silence"), [TapeScene(0.0, 0, "speech")], []])
def test_silence_a_fitting_tape_and_no_scenes_refuse_nothing(tape, scenes):
    timeline = _Timeline(scenes)
    noise = _noise(tape)
    assert scene_suppress.frame_weights(tape, noise, timeline) is None
    marker = object()
    assert scene_suppress.gated(marker, tape, noise, timeline) is marker


def test_a_cluster_too_short_for_a_print_keeps_the_suppressor(tape):
    scenes = [TapeScene(0.0, 0, "speech"), TapeScene(25.0 * RATE, 1, "mixed"), TapeScene(25.2 * RATE, 0, "speech")]
    assert scene_suppress.frame_weights(tape, _noise(tape), _Timeline(scenes)) is None


def test_a_cluster_outside_the_render_is_not_judged(tape):
    scenes = _scenes("speech")[:1] + [TapeScene(500.0 * RATE, 7, "mixed")]
    assert scene_suppress.frame_weights(tape, _noise(tape), _Timeline(scenes)) is None


class _Halver:
    """A suppressor that halves every frame and records its seeks."""

    def __init__(self):
        self.seeks = []

    def seek(self, frame):
        """Records the block's first frame."""
        self.seeks.append(frame)

    def apply_pair(self, reference, restored):
        """Half of every restored frame."""
        del reference
        return restored * 0.5


def test_the_gate_weighs_each_frame_of_its_block():
    inner = _Halver()
    gate = scene_suppress.SceneGate(inner, np.array([1.0, 1.0, 0.5, 0.0]))
    block = np.ones((3, 2, 5), dtype=np.complex128)
    gate.seek(2)
    assert np.allclose(gate.apply_pair(block, block)[:, 0, 0], [0.75, 1.0, 1.0])
    gate.seek(0)
    assert np.array_equal(gate.apply_pair(block, block)[:2], block[:2] * 0.5)
    assert inner.seeks == [2, 0]


def test_the_stage_keeps_the_kept_scenes_bit_for_bit(tape, tmp_path, monkeypatch):
    plain = reference_suppress.suppress(tape, tape, tmp_path / "off", SETTINGS)
    monkeypatch.setattr(reference_suppress, "TWO_PASS_SCENE_SUPPRESS", True)
    monkeypatch.setattr(analysis_timeline, "for_folder", lambda _start: _Timeline(_scenes()))
    held = reference_suppress.suppress(tape, tape, tmp_path / "on", SETTINGS)
    assert (bool(reference_suppress.is_output(held)), (held.name != plain.name)) == (True, True)
    source, off, on = (sf.read(str(path), dtype="float32")[0] for path in (tape, plain, held))
    kept, refused = slice(0, 19 * RATE), slice(21 * RATE, 39 * RATE)
    assert np.array_equal(on[kept], off[kept])
    np.testing.assert_allclose(on[refused], source[refused], atol=1e-6)
    assert np.std(off[refused]) < 0.9 * np.std(source[refused])


def test_without_a_timeline_the_name_and_the_bytes_stay(tape, tmp_path, monkeypatch):
    plain = reference_suppress.suppress(tape, tape, tmp_path / "off", SETTINGS)
    monkeypatch.setattr(reference_suppress, "TWO_PASS_SCENE_SUPPRESS", True)
    monkeypatch.setattr(analysis_timeline, "for_folder", lambda _start: None)
    held = reference_suppress.suppress(tape, tape, tmp_path / "on", SETTINGS)
    assert held.name == plain.name
    assert np.array_equal(*(sf.read(str(path), dtype="float32")[0] for path in (plain, held)))


def test_the_timeline_carries_the_scenes(tmp_path):
    path = tmp_path / "vhs_segments.json"
    scenes = [{"start": 0, "cluster": 2, "route": "speech"}, {"start": 48000, "cluster": 5, "route": "silence"}]
    path.write_text(json.dumps({"rate": 48000, "scenes": scenes}), encoding="utf-8")
    assert analysis_timeline._tape_scenes(path, 24000) == (TapeScene(0.0, 2, "speech"), TapeScene(24000.0, 5, "silence"))


def test_the_key_is_off_asks_for_the_timeline_and_the_planned_preset_turns_it_on():
    assert config.CONFIG["two_pass_scene_suppress"] is False
    assert not two_pass_maps.timeline_enabled()
    overrides = two_pass_presets.DEFAULT_PRESETS["planned_cathar"]["overrides"]
    assert overrides["two_pass_scene_suppress"] is True
    assert two_pass_maps.timeline_enabled(overrides)
