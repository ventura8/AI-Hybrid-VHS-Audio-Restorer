"""The chunked stem split: an identity separator gives back the input per stem, chunks resume, limited chunks retry."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf

import modules.processing as processing
from modules import denoise_chunking as chunking
from modules import stem_chunking, wav_rf64

RATE = 8000
CHUNK_SECONDS = 5  # with the 2 s overlap: four chunks over 10 s
GRID = chunking.Grid(stride=1000, context=1000)
SUFFIXES = ("_(Vocals)_model.wav", "_(Instrumental)_model.wav")


@pytest.fixture(autouse=True)
def _small_grid(monkeypatch):
    """Small grid."""
    monkeypatch.setattr(chunking, "grid_after_fetch", lambda *_args: GRID)


def _source(tmp_path, peak=0.4, seconds=10):
    """Source."""
    rng = np.random.default_rng(7)
    audio = rng.uniform(-1.0, 1.0, (seconds * RATE, 2)).astype(np.float32)
    audio *= peak / np.abs(audio).max()
    path = tmp_path / "tape.wav"
    sf.write(str(path), audio, RATE, subtype="FLOAT")
    return path, audio


def _identity(calls, vocal_gain=lambda _chunk, _audio: 1.0):
    """A separator whose vocals are the chunk (times `vocal_gain`) and whose background is half the chunk."""

    def separate_chunk(chunk_wav, out_dir):
        calls.append(Path(chunk_wav).name)
        audio, rate = sf.read(str(chunk_wav), dtype="float32", always_2d=True)
        outputs = []
        for suffix, gain in zip(SUFFIXES, (vocal_gain(Path(chunk_wav), audio), 0.5)):
            path = out_dir / (Path(chunk_wav).stem + suffix)
            sf.write(str(path), audio * gain, rate, subtype="FLOAT")
            outputs.append(path)
        return outputs

    return separate_chunk


def _read(path):
    """Read."""
    return sf.read(str(path), dtype="float32", always_2d=True)[0]


@pytest.fixture(name="keep_chunks")
def _keep_chunks(monkeypatch):
    """The run stops after the join, before its chunks are deleted, as an interrupted run would."""
    monkeypatch.setattr(chunking, "discard_chunks", lambda *_args: False)


def test_identity_stems_join_back_to_the_input(tmp_path):
    """Identity stems join back to the input."""
    source, audio = _source(tmp_path)
    calls = []
    outputs = stem_chunking.run(source, tmp_path, _identity(calls), chunk_seconds=CHUNK_SECONDS)
    assert len(calls) == 4
    assert [Path(path).name for path in outputs] == sorted("tape" + suffix for suffix in SUFFIXES)
    vocals, background = Path(outputs[1]), Path(outputs[0])
    np.testing.assert_allclose(_read(vocals), audio, atol=1e-6)
    np.testing.assert_allclose(_read(background), audio * 0.5, atol=1e-6)
    assert sf.info(str(vocals)).format == "WAV"


@pytest.mark.usefixtures("keep_chunks")
def test_a_second_run_reuses_every_finished_chunk(tmp_path):
    """A second run reuses every finished chunk."""
    source, _audio = _source(tmp_path)
    calls = []
    stem_chunking.run(source, tmp_path, _identity(calls), chunk_seconds=CHUNK_SECONDS)
    calls.clear()
    stem_chunking.run(source, tmp_path, _identity(calls), chunk_seconds=CHUNK_SECONDS)
    assert not calls


@pytest.mark.usefixtures("keep_chunks")
def test_an_interrupted_chunk_is_separated_again(tmp_path):
    """An interrupted chunk is separated again."""
    source, _audio = _source(tmp_path)
    calls = []
    stem_chunking.run(source, tmp_path, _identity(calls), chunk_seconds=CHUNK_SECONDS)
    marker = next(tmp_path.glob("stem_chunks_*")) / "out_0001" / stem_chunking.DONE_MARKER
    marker.unlink()
    calls.clear()
    stem_chunking.run(source, tmp_path, _identity(calls), chunk_seconds=CHUNK_SECONDS)
    assert calls == ["chunk_0001.wav"]


@pytest.mark.usefixtures("keep_chunks")
def test_a_limited_chunk_is_separated_again_at_half_scale(tmp_path):
    """A limited chunk is separated again at half scale."""
    source, audio = _source(tmp_path)
    calls = []
    # Full scale on the first pass, the chunk itself on the half-scale retry.
    separate = _identity(calls, vocal_gain=lambda chunk, audio: 1.0 if "retry" in chunk.name else 1.0 / np.abs(audio).max())
    outputs = stem_chunking.run(source, tmp_path, separate, chunk_seconds=CHUNK_SECONDS)
    assert sum("retry" in name for name in calls) == 4
    np.testing.assert_allclose(_read(outputs[1]), audio, atol=1e-6)
    calls.clear()
    stem_chunking.run(source, tmp_path, separate, chunk_seconds=CHUNK_SECONDS)
    assert not calls


def test_the_join_applies_the_whole_file_peak_rule_per_stem(tmp_path):
    """The join applies the whole file peak rule per stem."""
    source, audio = _source(tmp_path, peak=0.95)
    outputs = stem_chunking.run(source, tmp_path, _identity([]), chunk_seconds=CHUNK_SECONDS)
    np.testing.assert_allclose(_read(outputs[1]), audio * (0.9 / 0.95), atol=1e-6)
    np.testing.assert_allclose(_read(outputs[0]), audio * 0.5, atol=1e-6)


def test_a_chunk_without_stems_fails(tmp_path):
    """A chunk without stems fails."""
    source, _audio = _source(tmp_path)
    with pytest.raises(RuntimeError, match="no stems"):
        stem_chunking.run(source, tmp_path, lambda _chunk, _out: [], chunk_seconds=CHUNK_SECONDS)


def test_chunks_with_different_stems_fail():
    """Chunks with different stems fail."""
    results = [({"_(Vocals).wav": Path("a")}, 1.0), ({"_(Other).wav": Path("b")}, 1.0)]
    with pytest.raises(RuntimeError, match="stem chunk 1"):
        stem_chunking.join_stems(Path("tape.wav"), Path("."), [], [], results)


def test_a_join_past_four_gib_is_written_rf64(tmp_path):
    """A join past four gib is written rf64."""
    target = tmp_path / "big.wav"
    with sf.SoundFile(str(tmp_path / "like.wav"), "w", samplerate=RATE, channels=2, subtype="FLOAT") as like:
        writer = chunking._float_writer(target, like, 2**30)
    with writer as out:
        out.write(np.zeros((10, 2), dtype=np.float32))
    assert wav_rf64.is_rf64(target)


def test_a_configured_chunk_length_is_clamped_to_two_hours(monkeypatch):
    """A configured chunk length is clamped to two hours."""
    monkeypatch.setattr(chunking, "NEURAL_CHUNK_SECONDS", 5 * 3600.0)
    assert chunking.resolved_chunk_seconds() == chunking.MAX_CHUNK_SECONDS


def test_a_chunk_stays_under_the_riff_limit_at_a_high_rate():
    """A chunk stays under the riff limit at a high rate."""
    seconds = chunking.riff_chunk_seconds(384000, 8)
    assert 0 < seconds < chunking.MAX_CHUNK_SECONDS
    frames = int(seconds * 384000) * 3
    ranges = chunking.plan(frames, 384000, chunking.MAX_CHUNK_SECONDS, stride=1, channels=8)
    assert ranges
    assert max(stop - start for start, stop in ranges) <= seconds * 384000
    assert chunking.riff_chunk_seconds(48000, 2) > chunking.MAX_CHUNK_SECONDS


def test_a_short_file_takes_the_one_pass_call(tmp_path):
    """A short file takes the one pass call."""
    source, _audio = _source(tmp_path, seconds=1)
    separator = MagicMock()
    separator.separate.return_value = ["v.wav", "b.wav"]
    with (
        patch.object(processing, "_loaded_separator", return_value=separator) as loaded,
        patch.object(stem_chunking, "run") as chunked,
    ):
        assert stem_chunking.separate(source, tmp_path, "m.ckpt", processing._loaded_separator) == ["v.wav", "b.wav"]
    loaded.assert_called_once_with(tmp_path, "m.ckpt")
    separator.separate.assert_called_once_with(str(source))
    chunked.assert_not_called()


def test_a_long_file_is_separated_in_chunks(tmp_path, monkeypatch):
    """A long file is separated in chunks."""
    source, _audio = _source(tmp_path)
    monkeypatch.setattr(chunking, "NEURAL_CHUNK_SECONDS", float(CHUNK_SECONDS))
    with patch.object(stem_chunking, "run", return_value=["joined"]) as chunked:
        assert stem_chunking.separate(source, tmp_path, "m.ckpt", processing._loaded_separator) == ["joined"]
    assert chunked.call_args.kwargs["model_name"] == "m.ckpt"


def test_the_chunk_separator_writes_at_full_scale(tmp_path):
    """The chunk separator writes at full scale."""
    stem = tmp_path / "chunk_(Vocals).wav"
    sf.write(str(stem), np.full((RATE, 2), 0.1, dtype=np.float32), RATE, subtype="FLOAT")
    separator = MagicMock()
    with patch.object(processing, "_loaded_separator", return_value=separator) as loaded:
        produced = stem_chunking.chunk_separator(processing._loaded_separator, "m.ckpt")(tmp_path / "chunk.wav", tmp_path)
    assert produced == [stem]
    loaded.assert_called_once_with(tmp_path, "m.ckpt", normalization_threshold=chunking.CHUNK_PEAK)


def test_a_finished_run_deletes_its_chunks(tmp_path):
    """Every stem joined whole: the chunk folder goes."""
    source, _audio = _source(tmp_path)
    outputs = stem_chunking.run(source, tmp_path, _identity([]), chunk_seconds=CHUNK_SECONDS)
    assert all(Path(path).is_file() for path in outputs)
    assert not list(tmp_path.glob("stem_chunks_*"))


def test_a_short_joined_stem_keeps_the_chunks(tmp_path, monkeypatch):
    """A joined stem missing frames keeps the chunks for the next run."""
    source, _audio = _source(tmp_path)
    monkeypatch.setattr(chunking, "_frames_of", lambda _path: 1)
    stem_chunking.run(source, tmp_path, _identity([]), chunk_seconds=CHUNK_SECONDS)
    assert list(tmp_path.glob("stem_chunks_*"))
