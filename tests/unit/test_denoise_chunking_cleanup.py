"""Duration-based chunking of the neural denoiser: the separator path, the chunk denoise and the chunk cleanup."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf

import modules.processing as processing
from modules import denoise_chunking as chunking

RATE = 100  # Hz: small files, exact frame arithmetic
OVERLAP = int(chunking.CHUNK_OVERLAP_SECONDS * RATE)
STRIDE = 50  # the models' patch stride is a 44.1 kHz sample count; scaled down for these files


FADE = 4  # the junction fade, scaled down with the stride


@pytest.fixture(autouse=True)
def _small_patch_stride():
    with patch("modules.denoise_chunking.PATCH_FRAMES", STRIDE), patch("modules.denoise_chunking.JUNCTION_FADE_FRAMES", FADE):
        yield


def _wav(path, seconds, peak=0.5, channels=2, seed=0):
    rng = np.random.default_rng(seed)
    data = (rng.standard_normal((int(seconds * RATE), channels)) * 0.2).astype(np.float32)
    data *= peak / np.abs(data).max()
    sf.write(str(path), data, RATE, subtype="FLOAT")
    return path


def _read(path):
    return sf.read(str(path), dtype="float32", always_2d=True)[0]


def _identity_denoiser(calls):
    """A stand-in separator that copies the chunk to its clean-stem name and counts its calls."""

    def denoise(chunk_wav, out_dir):
        calls.append(chunk_wav.name)
        out_dir.mkdir(parents=True, exist_ok=True)
        produced = out_dir / f"{chunk_wav.stem}_(No Noise)_UVR-DeNoise.wav"
        sf.write(str(produced), _read(chunk_wav), RATE, subtype="FLOAT")
        return produced

    return denoise


# --------------------------------------------------------------------------- plan


def test_joined_name_keeps_the_separator_suffix():
    assert chunking.joined_name("a/b/track.wav", "c/chunk_0003.wav", "c/chunk_0003_(No Noise)_M.wav") == "track_(No Noise)_M.wav"


# --------------------------------------------------------------------------- processing integration


def test_run_denoise_separator_takes_the_chunked_path_for_a_long_track(tmp_path):
    joined = tmp_path / "joined.wav"
    _wav(joined, 3)
    with (
        patch("modules.processing._denoise_chunking.duration_needs_chunking", return_value=True),
        patch("modules.processing._denoise_chunking.run", return_value=joined) as run,
        patch("modules.processing._build_separator") as build,
    ):
        result = processing._run_denoise_separator(tmp_path / "in.wav", tmp_path / "out", "Selected", "warn", "err")
    assert result == joined
    assert run.call_count == 1
    assert build.call_count == 0


def test_run_denoise_separator_takes_the_whole_path_for_a_short_track(tmp_path):
    with (
        patch("modules.processing._denoise_chunking.duration_needs_chunking", return_value=False),
        patch("modules.processing._denoise_chunking.run") as run,
        patch("modules.processing._denoise_whole", return_value=_wav(tmp_path / "clean.wav", 3)) as whole,
    ):
        processing._run_denoise_separator(tmp_path / "in.wav", tmp_path / "out", "Selected", "warn", "err")
    assert whole.call_count == 1
    assert run.call_count == 0


def test_denoise_one_chunk_writes_at_full_scale_and_returns_the_clean_stem(tmp_path):
    out_dir = tmp_path / "out_0000"
    separator = MagicMock()

    def separate(_path):
        _wav(out_dir / "chunk_0000_(No Noise)_M.wav", 3)

    separator.separate.side_effect = separate
    with (
        patch("modules.processing._build_separator", return_value=separator) as build,
        patch("modules.processing._load_separator_model"),
    ):
        produced = processing._denoise_one_chunk("M.pth")(tmp_path / "chunk_0000.wav", out_dir)
    assert produced.name == "chunk_0000_(No Noise)_M.wav"
    assert build.call_args.kwargs["normalization_threshold"] == chunking.CHUNK_PEAK


def test_denoise_one_chunk_raises_when_the_separator_wrote_no_clean_stem(tmp_path):
    chunk_step = processing._denoise_one_chunk("M.pth")
    chunk_wav, out_dir = Path("chunk_0000.wav"), tmp_path / "out_0000"
    with (
        patch("modules.processing._build_separator", return_value=MagicMock()),
        patch("modules.processing._load_separator_model"),
        pytest.raises(RuntimeError, match="no clean stem"),
    ):
        chunk_step(chunk_wav, out_dir)


# --------------------------------------------------------------------------- the chunks after the join


def test_a_finished_run_deletes_its_chunks(tmp_path):
    source = _wav(tmp_path / "in.wav", 30)
    joined = chunking.run(source, tmp_path / "out", _identity_denoiser([]), chunk_seconds=7)
    assert joined.is_file()
    assert not list((tmp_path / "out").glob("chunks_*"))


def test_a_failed_join_keeps_the_chunks_for_the_resume(tmp_path, monkeypatch):
    source = _wav(tmp_path / "in.wav", 30)

    def failing_join(*_args):
        raise RuntimeError("join failed")

    monkeypatch.setattr(chunking, "join", failing_join)
    denoiser = _identity_denoiser([])
    with pytest.raises(RuntimeError, match="join failed"):
        chunking.run(source, tmp_path / "out", denoiser, chunk_seconds=7)
    assert list((tmp_path / "out").glob("chunks_*/out_*"))


def _chunk_dir_and_target(tmp_path):
    chunk_dir = tmp_path / "chunks"
    chunk_dir.mkdir()
    target = _wav(tmp_path / "joined.wav", 2)
    return chunk_dir, target, sf.info(str(target)).frames


@pytest.mark.parametrize("missing", [False, True])
def test_discard_chunks_keeps_the_folder_when_a_target_is_short_or_missing(tmp_path, missing):
    chunk_dir, target, frames = _chunk_dir_and_target(tmp_path)
    checked = (tmp_path / "missing.wav", frames) if missing else (target, frames + 1)
    assert chunking.discard_chunks(chunk_dir, [checked[0]], checked[1]) is False
    assert chunk_dir.is_dir()


def test_discard_chunks_deletes_the_folder_when_every_target_is_whole(tmp_path):
    chunk_dir, target, frames = _chunk_dir_and_target(tmp_path)
    assert chunking.discard_chunks(chunk_dir, [target], frames) is True
    assert not chunk_dir.exists()


def test_discard_chunks_logs_at_info_what_a_locked_rmtree_left(tmp_path, monkeypatch):
    chunk_dir, target, frames = _chunk_dir_and_target(tmp_path)
    (chunk_dir / "locked.wav").write_bytes(b"x")
    messages = []
    monkeypatch.setattr(chunking.shutil, "rmtree", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(chunking, "log_msg", lambda message, **kwargs: messages.append((message, kwargs)))
    assert ((chunking.discard_chunks(chunk_dir, [target], frames) is True), len(messages), (str(chunk_dir) in messages[0][0])) == (
        True,
        1,
        True,
    )
    assert "1 file(s) remain" in messages[0][0]
    assert "WARNING" not in messages[0][0]
    assert not messages[0][1]


def test_discard_chunks_logs_nothing_when_the_folder_is_gone(tmp_path, monkeypatch):
    chunk_dir, target, frames = _chunk_dir_and_target(tmp_path)
    messages = []
    monkeypatch.setattr(chunking, "log_msg", lambda message, **_kwargs: messages.append(message))
    assert chunking.discard_chunks(chunk_dir, [target], frames) is True
    assert not messages
