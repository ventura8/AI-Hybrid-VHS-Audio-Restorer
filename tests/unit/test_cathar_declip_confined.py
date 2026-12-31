"""`cathar_declip_confined`: the chunk plan, the splice and the runner's wiring, with a stand-in declip."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from modules import cathar, cathar_declip_confined, config, wav_blocks, wav_rf64

RATE = 48000


@pytest.fixture(autouse=True)
def _spade(monkeypatch):
    """The method these tests are about, whatever this computer's config.yaml says."""
    monkeypatch.setattr(config, "CATHAR_DECLIP_METHOD", "spade")


def test_clipped_runs_groups_consecutive_indices():
    assert cathar_declip_confined.clipped_runs(np.zeros(0, dtype=np.int64)) == []
    clips = np.array([5, 6, 7, 20, 40, 41], dtype=np.int64)
    assert cathar_declip_confined.clipped_runs(clips) == [(5, 8), (20, 21), (40, 42)]


def test_chunk_bounds_widen_align_and_merge():
    total = 20 * RATE
    clips = np.array([3 * RATE + 7, 3 * RATE + 8, 4 * RATE + 1, 15 * RATE + 3], dtype=np.int64)
    chunks = cathar_declip_confined.chunk_bounds(clips, total, RATE)
    assert (len(chunks), bool(all(bound % 256 == 0 for chunk in chunks for bound in chunk))) == (2, True)
    assert chunks[0][0] <= 2 * RATE + 7
    assert chunks[0][1] >= 5 * RATE + 2
    assert chunks[1][0] <= 14 * RATE + 3


def test_chunk_bounds_clamp_to_the_file():
    total = RATE + RATE // 2 + 11
    clips = np.array([100, total - 2], dtype=np.int64)
    assert cathar_declip_confined.chunk_bounds(clips, total, RATE) == [(0, total)]


def test_splice_writes_only_clipped_samples():
    chunk = np.array([[0.5, 0.96], [-0.97, 0.1]], dtype=np.float32)
    repaired = np.full_like(chunk, 2.0)
    assert np.array_equal(cathar_declip_confined.splice(chunk, repaired, 0.95), np.array([[0.5, 2.0], [2.0, 0.1]], dtype=np.float32))


def _fake_runner(calls):
    def runner(_cmd_args, part, out, _task_desc, total_duration):
        assert total_duration is None
        audio, rate = sf.read(str(part), dtype="float32", always_2d=True)
        calls.append(audio.shape[0])
        sf.write(str(out), np.clip(audio * 2.0, -4.0, 4.0), rate, subtype="FLOAT")

    return runner


def _write(path, audio):
    sf.write(str(path), audio, RATE, subtype="FLOAT")
    return path


def test_runner_copies_a_file_without_clips(tmp_path):
    audio = np.full((RATE, 2), 0.5, dtype=np.float32)
    calls = []
    runner = cathar_declip_confined.confined(_fake_runner(calls), 0.95)
    runner(["declip"], _write(tmp_path / "in.wav", audio), tmp_path / "out.wav", "task", 1.0)
    assert calls == []
    assert np.array_equal(sf.read(str(tmp_path / "out.wav"), dtype="float32", always_2d=True)[0], audio)


def test_runner_rewrites_only_clipped_samples_in_their_chunks(tmp_path):
    audio = np.full((6 * RATE, 2), 0.5, dtype=np.float32)
    audio[3 * RATE + 5, 1] = 0.96
    calls = []
    runner = cathar_declip_confined.confined(_fake_runner(calls), 0.95)
    runner(["declip"], _write(tmp_path / "in.wav", audio), tmp_path / "out.wav", "task")
    result = sf.read(str(tmp_path / "out.wav"), dtype="float32", always_2d=True)[0]
    expected = audio.copy()
    expected[3 * RATE + 5, 1] = 1.92
    assert np.array_equal(result, expected)
    assert len(calls) == 1
    assert calls[0] < audio.shape[0]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["in.wav", "out.wav"]


def test_a_chunk_of_the_wrong_shape_fails(tmp_path):
    def short(_cmd_args, part, out, _task_desc, _total_duration):
        audio, rate = sf.read(str(part), dtype="float32", always_2d=True)
        sf.write(str(out), audio[:-1], rate, subtype="FLOAT")

    chunk = np.full((RATE, 2), 0.96, dtype=np.float32)
    source = _write(tmp_path / "in.wav", chunk)
    with pytest.raises(ValueError, match="chunk"):
        cathar_declip_confined.run(short, 0.95, (["declip"], tmp_path / "x.tmp.wav", "task"), source)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["in.wav", "x.tmp.wav"]


def test_dense_chunk_uses_rf64_and_bounded_reads(tmp_path, monkeypatch):
    audio = np.full((8192, 2), 0.5, dtype=np.float32)
    audio[::512, 0] = 1.0
    source = _write(tmp_path / "in.wav", audio)
    target = tmp_path / "out.wav"
    monkeypatch.setattr(wav_rf64, "RIFF_SIZE_MAX", wav_rf64.HEADER_ROOM + 32000)
    monkeypatch.setattr(wav_blocks, "BLOCK", 1000)
    real_read = sf.SoundFile.read

    def bounded(handle, frames=-1, *args, **kwargs):
        assert 0 <= frames <= wav_blocks.BLOCK
        return real_read(handle, frames, *args, **kwargs)

    def runner(_args, part, out, *_rest):
        assert wav_rf64.is_rf64(part)
        wav_blocks.copy_float(part, out, gain=2.0)

    monkeypatch.setattr(cathar_declip_confined, "SCAN_BLOCK", wav_blocks.BLOCK)
    monkeypatch.setattr(sf.SoundFile, "read", bounded)
    chunks = cathar_declip_confined.run(runner, 0.95, (["declip"], target, "task"), source)
    assert chunks == [(0, len(audio))]
    assert wav_rf64.is_rf64(target)
    audio[::512, 0] = 2.0
    with sf.SoundFile(target) as handle:
        np.testing.assert_array_equal(real_read(handle), audio)


@pytest.mark.parametrize(
    ("enabled", "mode", "threshold", "wrapped"),
    [(False, "always", 0.95, False), (True, "detected", 0.95, False), (True, "always", "detected", False), (True, "always", 0.95, True)],
)
def test_confined_runner_only_under_always_with_a_fixed_threshold(monkeypatch, enabled, mode, threshold, wrapped):
    monkeypatch.setattr(cathar, "CATHAR_DECLIP_CONFINED", enabled)
    monkeypatch.setattr(cathar, "CATHAR_DECLIP_MODE", mode)
    base = object()
    assert (cathar._confined_runner(base, threshold) is not base) is wrapped


def test_the_social_method_keeps_the_whole_file(monkeypatch):
    monkeypatch.setattr(cathar, "CATHAR_DECLIP_CONFINED", True)
    monkeypatch.setattr(cathar, "CATHAR_DECLIP_MODE", "always")
    monkeypatch.setattr(config, "CATHAR_DECLIP_METHOD", "social")
    assert cathar._confined_runner("base", 0.95) == "base"


def test_the_declip_step_takes_the_confined_runner(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(cathar, "_confined_runner", lambda runner, threshold: seen.setdefault("args", (runner, threshold)) and "runner")
    monkeypatch.setattr(cathar, "_declip_runner", lambda _input, _threshold: "base")
    monkeypatch.setattr(cathar, "_run_confinable", lambda *args: args[5])
    assert cathar._cathar_declip_step(Path(tmp_path / "in.wav"), tmp_path, threshold=0.95) == "runner"
    assert seen["args"] == ("base", 0.95)


def test_it_is_the_default(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text('process_mode: "cathar"\n', encoding="utf-8")
    monkeypatch.setattr(config, "_find_config_path", lambda: path)
    assert config.load_config()[0]["cathar_declip_confined"] is True
