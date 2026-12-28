"""The planned hiss versions (`modules/planned_hiss.py`): the safe version turned down where the source holds only hiss."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from modules import (
    config,
    planned_hiss,
    planned_hiss_gain,
    two_pass,
    two_pass_cathar_auto,
    two_pass_disk,
    two_pass_presets,
    two_pass_region,
    two_pass_switch,
)
from modules.vhs_segments import Segmentation
from tests.unit.test_two_pass import _scene

RATE, SECONDS = 44100, 24
APL, CATHAR = two_pass_presets.APL, two_pass_presets.CATHAR
LIGHT, MIDDLE, DEEP = two_pass_presets.DERIVED_CANDIDATES
HISS_HZ = (5000.0, 12000.0)


def _speech(seconds):
    """Harmonic syllables with 2 s pauses between 3 s phrases, on a 44.1 kHz timeline."""
    time = np.arange(seconds * RATE) / RATE
    voice = sum(np.sin(2 * np.pi * 150 * k * time) / k for k in range(1, 20))
    syllables = np.clip(np.sin(2 * np.pi * 3 * time), 0, 1) * (time % 5 < 3)
    return 0.1 * voice * syllables


@pytest.fixture(scope="module", name="tape")
def _tape(tmp_path_factory):
    """`(source, safe version)`: speech over hiss, and the same with the hiss 12 dB down and 100 samples late."""
    folder = tmp_path_factory.mktemp("planned_hiss")
    hiss = np.random.default_rng(3).standard_normal((SECONDS * RATE, 2)) * 0.01
    voice = _speech(SECONDS)[:, None]
    sf.write(folder / "source.wav", voice + hiss, RATE, subtype="FLOAT")
    sf.write(folder / "safe.wav", np.roll(voice + 0.25 * hiss, 100, axis=0), RATE, subtype="FLOAT")
    return folder / "source.wav", folder / "safe.wav"


def _scenes(*seconds):
    return Segmentation(RATE, [_scene(a * RATE, b * RATE) for a, b in seconds], [])


def _versions(tape, folder, names=two_pass_presets.DERIVED_CANDIDATES, scenes=((0, 10), (10, SECONDS))):
    with planned_hiss.on_scenes(_scenes(*scenes)):
        found = planned_hiss.render(*tape, folder, names)
    return {name: sf.read(path, dtype="float32")[0] for name, path in found.items()}


@pytest.fixture(scope="module", name="rendered")
def _rendered(tape, tmp_path_factory):
    return _versions(tape, tmp_path_factory.mktemp("versions") / "v")


def _band_db(audio, seconds, band):
    """The mean level in `band` (Hz) over `seconds` = `(start, stop)`."""
    first, stop = (int(edge * RATE) for edge in seconds)
    power = np.abs(np.fft.rfft(audio[first:stop, 0].astype(float))) ** 2
    freqs = np.fft.rfftfreq(stop - first, 1 / RATE)
    return 10 * np.log10(power[(freqs > band[0]) & (freqs < band[1])].mean())


def test_a_stronger_version_leaves_less_hiss_in_a_pause(tape, rendered):
    safe = sf.read(tape[1], dtype="float32")[0]
    levels = [_band_db(audio, (13.5, 14.5), HISS_HZ) for audio in (safe, rendered[LIGHT], rendered[MIDDLE], rendered[DEEP])]
    assert levels[0] - 3 > levels[1] > levels[2] - 0.01
    assert levels[2] > levels[3] - 0.01


def test_the_programme_and_the_room_keep_their_level(tape, rendered):
    safe = sf.read(tape[1], dtype="float32")[0]
    for audio in rendered.values():
        assert _band_db(audio, (10, 13), (100, 1200)) == pytest.approx(_band_db(safe, (10, 13), (100, 1200)), abs=0.05)
        assert _band_db(audio, (13.5, 14.5), (100, 1200)) == pytest.approx(_band_db(safe, (13.5, 14.5), (100, 1200)), abs=0.2)


def test_the_blocks_give_the_whole_tapes_samples(tape, rendered, tmp_path, monkeypatch):
    monkeypatch.setattr(planned_hiss, "CORE_FRAMES", planned_hiss_gain.RESIDUAL_STEP)
    blocks = _versions(tape, tmp_path / "v")
    for name, audio in rendered.items():
        assert len(audio) == SECONDS * RATE
        assert np.abs(blocks[name] - audio).max() < 1e-6


def test_a_tape_without_a_hiss_only_cell_keeps_every_sample(tape, tmp_path, monkeypatch):
    monkeypatch.setattr(planned_hiss_gain, "_kept", lambda over_db, _own: np.ones_like(over_db))
    safe = sf.read(tape[1], dtype="float32")[0]
    for audio in _versions(tape, tmp_path / "v").values():
        np.testing.assert_array_equal(audio, safe)


def test_a_resume_keeps_the_versions_and_another_scene_cut_writes_them_again(tape, tmp_path, monkeypatch):
    written = []
    monkeypatch.setattr(planned_hiss, "_write", lambda *a: written.append(sorted(a[3])) or [path.touch() for path in a[3].values()])
    folder = tmp_path / "v"
    for scenes in (((0, 24),), ((0, 24),), ((0, 12), (12, 24))):
        with planned_hiss.on_scenes(_scenes(*scenes)):
            planned_hiss.render(*tape, folder, (LIGHT, DEEP))
    assert written == [sorted((LIGHT, DEEP))] * 2


def test_a_mute_tape_shorter_than_a_block_comes_back_as_it_was(tmp_path):
    silent = tmp_path / "silent.wav"
    sf.write(silent, np.zeros((5000, 1)), RATE, subtype="FLOAT")
    found = planned_hiss.render(silent, silent, tmp_path / "v", (DEEP,))
    assert not np.any(sf.read(found[DEEP])[0])
    assert sf.info(str(found[DEEP])).frames == 5000


def test_a_long_scenes_rows_are_thinned(monkeypatch):
    monkeypatch.setattr(planned_hiss, "MAX_SCENE_ROWS", 100)
    rows = planned_hiss._SceneRows((0, 1000), np.zeros(1000, dtype=bool))
    assert (len(rows.wanted), rows.has_pauses) == (100, False)


@pytest.mark.parametrize("lag, want", [(2, [0, 0, 1, 2]), (-1, [2, 3, 4, 0])])
def test_the_source_moves_onto_the_safe_versions_timeline(lag, want):
    moved = planned_hiss._shifted(np.array([1, 2, 3, 4], dtype=np.float32), lag, 4, np.empty)
    assert moved.tolist() == want


# The candidate list.


def test_every_mode_compares_the_planned_hiss_versions(monkeypatch):
    monkeypatch.setattr(config, "TWO_PASS_PRESETS", two_pass_presets.default_presets())
    monkeypatch.setattr(config, "TWO_PASS_REGION_CANDIDATES", [DEEP, "planned_apl"])
    for mode, want in ((CATHAR, [DEEP]), (APL, [DEEP, "planned_apl"])):
        with two_pass_cathar_auto.running(mode):
            assert two_pass_region.region_candidates() == want
            assert two_pass_region._comparable(DEEP)


def test_a_preset_cannot_take_a_planned_hiss_versions_name(capsys):
    row = {"engine": CATHAR, "overrides": {}}
    assert two_pass_presets.normalize_presets({DEEP: row}, set()) == two_pass_presets.default_presets()
    assert DEEP in capsys.readouterr().out


def test_the_disk_estimate_counts_engine_renders_only(monkeypatch):
    monkeypatch.setattr(config, "TWO_PASS_REGION_SELECT", True)
    monkeypatch.setattr(config, "TWO_PASS_REGION_CANDIDATES", list(two_pass_presets.REGION_CANDIDATES))
    assert two_pass_disk.whole_tape_renders() == 3


def _alternates(monkeypatch, tmp_path, render):
    monkeypatch.setattr(config, "TWO_PASS_REGION_SELECT", True)
    monkeypatch.setattr(config, "TWO_PASS_REGION_CANDIDATES", [LIGHT, DEEP])
    monkeypatch.setattr(planned_hiss, "render", render)
    incumbent = two_pass.Incumbent(tmp_path / "safe.wav", {}, engine=APL)
    return two_pass_switch.render_alternates(tmp_path / "o.wav", tmp_path, incumbent, 1.0)


def test_the_versions_are_written_once_from_the_finished_safe_version(tmp_path, monkeypatch):
    calls = []

    def render(original, safe, folder, names):
        calls.append((original.name, safe.name, folder.name, names))
        return {name: folder / f"{name}.wav" for name in names}

    found = _alternates(monkeypatch, tmp_path, render)
    assert calls == [("o.wav", "safe.wav", "planned_hiss", (LIGHT, DEEP))]
    assert {name: Path(path).name for name, path in found.items()} == {LIGHT: f"{LIGHT}.wav", DEEP: f"{DEEP}.wav"}


def test_a_failed_version_is_left_out(tmp_path, monkeypatch):
    def broken(*_args):
        raise ValueError("no hiss")

    assert not _alternates(monkeypatch, tmp_path, broken)


def test_no_engine_worker_takes_a_planned_hiss_version(monkeypatch):
    monkeypatch.setattr(config, "TWO_PASS_REGION_SELECT", True)
    monkeypatch.setattr(config, "TWO_PASS_REGION_CANDIDATES", [LIGHT, DEEP])
    assert two_pass_switch._alternate_spec(LIGHT) == (None, None)
    assert two_pass_switch.candidate_engines(APL) == set()
    held = {"original": "o.wav", "duration": 1.0, "folder": "f", "engine": CATHAR}
    two_pass_switch.start_cathar_alternates(held)
    two_pass_switch.render_apl_beside(held)
    assert set(held) == {"original", "duration", "folder", "engine"}


def test_the_strengths_are_the_tested_ones():
    assert planned_hiss.STRENGTHS == {
        LIGHT: planned_hiss_gain.Strength(12.0, 1.5),
        MIDDLE: planned_hiss_gain.Strength(24.0, 3.5),
        DEEP: planned_hiss_gain.Strength(24.0, None),
    }


def test_an_unread_anchor_leaves_the_floor_alone(monkeypatch):
    unread = SimpleNamespace(level=np.array([np.nan, 1.0]), centres=np.array([1.0, 2.0]))
    monkeypatch.setattr("modules.ear.judge._source_side", lambda *_a: (None, SimpleNamespace(for_programme=lambda: unread), 0.0))
    assert planned_hiss._anchor_db((None, None, RATE), np.arange(3.0)) is None
    tape = planned_hiss_gain.Tape(np.arange(3.0), None, (), None, 1.0)
    assert planned_hiss_gain._over_anchor(tape, None) == 0.0


def _two_scene_tape(folder):
    """Two 12 s scenes: quiet hiss then 20 dB louder hiss, both with speech-like bursts and pauses."""
    half = (SECONDS // 2) * RATE
    hiss = np.random.default_rng(7).standard_normal((SECONDS * RATE, 2))
    hiss[:half] *= 0.001
    hiss[half:] *= 0.01
    voice = _speech(SECONDS)[:, None]
    source, safe = folder / "source.wav", folder / "safe.wav"
    sf.write(source, voice + hiss, RATE, subtype="FLOAT")
    sf.write(safe, voice + 0.25 * hiss, RATE, subtype="FLOAT")
    return source, safe


def test_a_hissier_scene_gets_its_own_pause_mask_and_cut(tmp_path):
    pair = _two_scene_tape(tmp_path)
    source = sf.read(pair[0], dtype="float32")[0].mean(axis=1)
    half = SECONDS // 2
    spans = planned_hiss._spans((RATE, ((0, half * RATE), (half * RATE, SECONDS * RATE))), RATE, len(source))
    whole = planned_hiss._frame_mask(planned_hiss._pause_mask(source, RATE), RATE, planned_hiss.frame_count(len(source)))
    assert whole[slice(*spans[1])].sum() < planned_hiss_gain.min_level_frames(RATE)
    out = _versions(pair, tmp_path / "v", (DEEP,), scenes=((0, half), (half, SECONDS)))
    safe = sf.read(pair[1], dtype="float32")[0]
    assert _band_db(out[DEEP], (18.5, 19.5), HISS_HZ) < _band_db(safe, (18.5, 19.5), HISS_HZ) - 6.0
    assert _band_db(out[DEEP], (15, 18), (100, 1200)) == pytest.approx(_band_db(safe, (15, 18), (100, 1200)), abs=0.1)


def _whole_gain(tape, source, output):
    src_p = planned_hiss._mono_power(source, 0, len(tape.pause))
    out_p = planned_hiss._mono_power(output, 0, len(tape.pause))
    return planned_hiss_gain.gain_db(tape, planned_hiss_gain.cells(tape, 0, src_p, out_p), planned_hiss.STRENGTHS[DEEP])


def test_scenes_with_enough_pauses_keep_their_mask_and_gain(tape, monkeypatch):
    source, output, rate, _state = planned_hiss._signals(*tape, np.empty)
    spans = planned_hiss._spans((RATE, ((0, 10 * RATE), (10 * RATE, SECONDS * RATE))), rate, len(output))
    whole = planned_hiss._frame_mask(planned_hiss._pause_mask(source, rate), rate, planned_hiss.frame_count(len(output)))
    monkeypatch.setattr(planned_hiss, "_fill_scene_pause", lambda *_a: pytest.fail("fallback ran with enough pauses"))
    built = planned_hiss._tape((source, output, rate), spans)
    np.testing.assert_array_equal(built.pause, whole)
    assert all(scene.anchor_db is None for scene in built.scenes)
    got = _whole_gain(built, source, output)
    monkeypatch.setattr(planned_hiss, "_scene_pauses", lambda _sig, pause, _spans, _freqs: (pause, {}))
    want = _whole_gain(planned_hiss._tape((source, output, rate), spans), source, output)
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("rate, offset", [(44100, 1), (48000, 7), (32000, 3)])
def test_half_second_of_pause_is_accepted_and_less_is_not(rate, offset):
    freqs = np.fft.rfftfreq(planned_hiss.FRAME, 1 / rate)
    nb = len(planned_hiss_gain.bands(freqs)[1])
    mask = np.zeros(500, dtype=bool)
    count = planned_hiss.frame_count(10 * rate)
    mask[slice(offset, offset + 25)] = True
    exact = int(planned_hiss._frame_mask(mask, rate, count).sum())
    assert exact == planned_hiss_gain.min_level_frames(rate)
    assert planned_hiss_gain.excess(np.full((exact, nb), 1e-6, dtype=np.float32), freqs, 100.0) is not None
    mask[offset + 24] = False
    short = int(planned_hiss._frame_mask(mask, rate, count).sum())
    assert short < exact
    assert planned_hiss_gain.excess(np.full((short, nb), 1e-6, dtype=np.float32), freqs, 100.0) is None


def test_a_scene_without_pauses_gets_no_cut(tmp_path):
    half = SECONDS // 2
    time = np.arange(half * RATE) / RATE
    steady = 0.1 * sum(np.sin(2 * np.pi * 150 * k * time) / k for k in range(1, 20))
    voice = np.concatenate([_speech(half), steady])[:, None]
    hiss = np.random.default_rng(11).standard_normal((SECONDS * RATE, 2)) * 0.01
    source, safe = tmp_path / "source.wav", tmp_path / "safe.wav"
    sf.write(source, voice + hiss, RATE, subtype="FLOAT")
    sf.write(safe, voice + 0.25 * hiss, RATE, subtype="FLOAT")
    sig = planned_hiss._signals(source, safe, np.empty)
    spans = planned_hiss._spans((RATE, ((0, half * RATE), (half * RATE, SECONDS * RATE))), sig[2], len(sig[1]))
    assert planned_hiss._tape(sig[:3], spans).scenes[1].excess_db is None
    out = _versions((source, safe), tmp_path / "v", (DEEP,), scenes=((0, half), (half, SECONDS)))
    safe_audio = sf.read(safe, dtype="float32")[0]
    assert _band_db(out[DEEP], (3.5, 4.5), HISS_HZ) < _band_db(safe_audio, (3.5, 4.5), HISS_HZ) - 6.0
    tail = slice((half + 1) * RATE, None)
    np.testing.assert_allclose(out[DEEP][tail], safe_audio[tail], atol=1e-6)
