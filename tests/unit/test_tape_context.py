"""The whole tape's prints and gain handed to a switched render (`modules/tape_context.py`) and the stages that read them."""

import json

import numpy as np
import soundfile as sf

from modules import cathar, denoise_chunking, spectral_suppress, tape_context

RATE = 16000


def _reference(path, peak=1.8):
    data = (0.05 * np.random.default_rng(0).standard_normal((RATE * 2, 2))).astype(np.float32)
    data[100] = peak
    sf.write(str(path), data, RATE, subtype="FLOAT")
    return path


def _prints(monkeypatch):
    noise, pause = np.full(5, 2.0), np.full(5, 3.0)
    monkeypatch.setattr(spectral_suppress, "reference_noise", lambda _wav: (noise, 21.5))
    monkeypatch.setattr(spectral_suppress, "pause_print", lambda _wav, _noise: pause)
    return noise, pause


def _built(tmp_path, monkeypatch, cathar_json=None):
    _prints(monkeypatch)
    folder = tape_context.build(_reference(tmp_path / "ref.wav"), tmp_path / "ctx", cathar_json)
    monkeypatch.setattr(tape_context.cfg, "TAPE_CONTEXT_DIR", str(folder))
    return folder


def test_without_a_context_nothing_is_read(monkeypatch):
    monkeypatch.setattr(tape_context.cfg, "TAPE_CONTEXT_DIR", "")
    assert tape_context.folder() is None
    assert tape_context.reference_print() is None
    assert tape_context.cathar_print() is None
    assert tape_context.input_gain() is None


def test_build_writes_the_prints_and_the_gain(tmp_path, monkeypatch):
    print_json = tmp_path / "print.np.json"
    print_json.write_text("{}", encoding="utf-8")
    folder = _built(tmp_path, monkeypatch, print_json)
    assert folder.name.startswith("tape_")
    assert not (tmp_path / "ctx" / "staging").exists()
    reference = tape_context.reference_print()
    assert (reference.depth, reference.noise.tolist(), reference.pause.tolist(), (abs(tape_context.input_gain() - 0.9 / 1.8) < 1e-6)) == (
        21.5,
        [2.0] * 5,
        [3.0] * 5,
        True,
    )
    assert tape_context.cathar_print() == folder / tape_context.CATHAR_NAME


def test_the_same_content_settles_in_the_same_folder(tmp_path, monkeypatch):
    first = _built(tmp_path, monkeypatch)
    assert tape_context.build(tmp_path / "ref.wav", tmp_path / "ctx") == first


def test_a_print_that_cannot_be_learned_is_left_out(tmp_path, monkeypatch):
    monkeypatch.setattr(spectral_suppress, "reference_noise", lambda _wav: (None, None))
    folder = tape_context.build(_reference(tmp_path / "ref.wav", peak=0.5), tmp_path / "ctx")
    monkeypatch.setattr(tape_context.cfg, "TAPE_CONTEXT_DIR", str(folder))
    assert tape_context.reference_print() is None
    assert tape_context.input_gain() == 1.0
    assert json.loads((folder / tape_context.GAIN_NAME).read_text(encoding="utf-8")) == {"gain": 1.0}


def test_the_reference_suppressor_reads_the_tapes_print(tmp_path, monkeypatch):
    _built(tmp_path, monkeypatch)
    monkeypatch.setattr(spectral_suppress, "reference_noise", lambda _wav: (np.zeros(5), 1.0))
    monkeypatch.setattr(spectral_suppress, "pause_print", lambda _wav, _noise: np.zeros(5))
    noise, depth = spectral_suppress._reference_noise("group.wav")
    assert (depth, noise.tolist()) == (21.5, [2.0] * 5)
    assert spectral_suppress._pause_print("group.wav", noise).tolist() == [3.0] * 5
    monkeypatch.setattr(tape_context.cfg, "TAPE_CONTEXT_DIR", "")
    assert spectral_suppress._reference_noise("group.wav")[1] == 1.0
    assert spectral_suppress._pause_print("group.wav", noise).tolist() == [0.0] * 5


def test_cathar_takes_the_tapes_print(tmp_path, monkeypatch):
    print_json = tmp_path / "print.np.json"
    print_json.write_text("{}", encoding="utf-8")
    folder = _built(tmp_path, monkeypatch, print_json)
    assert cathar._learned_print(tmp_path / "group.wav", tmp_path, 10.0) == folder / tape_context.CATHAR_NAME


def test_the_separator_input_takes_the_tapes_gain(tmp_path, monkeypatch):
    _built(tmp_path, monkeypatch)
    with sf.SoundFile(str(tmp_path / "ref.wav")) as handle:
        assert abs(denoise_chunking.input_gain(handle) - 0.5) < 1e-6
    group = tmp_path / "group.wav"
    sf.write(str(group), np.full((RATE, 1), 0.4, dtype=np.float32), RATE, subtype="FLOAT")
    scaled = tape_context.scaled_input(group, tmp_path / "denoised")
    assert scaled.parent == tmp_path / "tape_gain"
    assert np.allclose(sf.read(str(scaled))[0], 0.2)
    assert tape_context.scaled_input(group, tmp_path / "denoised") == scaled


def test_a_rewritten_input_is_scaled_again(tmp_path, monkeypatch):
    """An input rewritten under the same name never takes the earlier copy (its size and time name the cache)."""
    _built(tmp_path, monkeypatch)
    group = tmp_path / "group.wav"
    sf.write(str(group), np.full((RATE, 1), 0.4, dtype=np.float32), RATE, subtype="FLOAT")
    scaled = tape_context.scaled_input(group, tmp_path / "denoised")
    sf.write(str(group), np.full((2 * RATE, 1), 0.8, dtype=np.float32), RATE, subtype="FLOAT")
    rewritten = tape_context.scaled_input(group, tmp_path / "denoised")
    assert rewritten != scaled
    assert np.allclose(sf.read(str(rewritten))[0], 0.4)


def test_without_a_context_the_separator_input_is_the_groups(tmp_path, monkeypatch):
    monkeypatch.setattr(tape_context.cfg, "TAPE_CONTEXT_DIR", "")
    path = _reference(tmp_path / "ref.wav")
    assert tape_context.scaled_input(path, tmp_path / "denoised") == path
    with sf.SoundFile(str(path)) as handle:
        assert abs(denoise_chunking.input_gain(handle) - 0.5) < 1e-6


def test_the_scaled_input_is_written_block_by_block(monkeypatch, tmp_path):
    """No whole-file read: the gain is applied per block, the samples those of the whole-file product."""
    from modules import wav_blocks

    path = tmp_path / "group.wav"
    data = (0.1 * np.random.default_rng(9).standard_normal((9000, 2))).astype(np.float32)
    sf.write(str(path), data, 44100, subtype="FLOAT")
    monkeypatch.setattr(tape_context, "input_gain", lambda: 1.7)
    monkeypatch.setattr(wav_blocks, "BLOCK", 1000)
    monkeypatch.setattr(tape_context.sf, "read", None)
    scaled = tape_context.scaled_input(path, tmp_path / "denoised")
    monkeypatch.undo()
    np.testing.assert_array_equal(sf.read(str(scaled), dtype="float32")[0], (data * 1.7).astype(np.float32))
