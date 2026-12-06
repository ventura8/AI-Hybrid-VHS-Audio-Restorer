"""`defect_span_apply.patch` on an ffmpeg-written WAV: its LIST/INFO string chunk no longer blocks the in-place repair.

libsndfile refuses read/write mode on a WAV whose header holds string data; the patch used to byte-copy the source
and open the copy "r+", which failed 009_vhs_bingo's buzz repair (screen 02) and, through the vanished-partial rule,
the whole file.
"""

import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from modules import defect_span_apply, memory_guard
from modules.hygiene import PARTIAL_MARKER

RATE = 8000
FFMPEG = shutil.which("ffmpeg")


def _half(signal, start, end, _rate, _span):
    return 0.5 * signal[start:end]


def _ffmpeg_wav(tmp_path, subtype_codec):
    """A stereo WAV written by ffmpeg (which adds its ISFT encoder tag), and its samples."""
    raw = tmp_path / "raw.wav"
    audio = np.random.default_rng(3).normal(0, 0.1, (RATE * 3, 2)).astype(np.float32)
    sf.write(raw, audio, RATE, subtype="FLOAT")
    made = tmp_path / "ffmpeg.wav"
    subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-y", "-i", str(raw), "-c:a", subtype_codec, str(made)], check=True)
    assert b"LIST" in made.read_bytes()[:4096]
    return made, sf.read(made, dtype="float64", always_2d=True)[0]


def _expected(samples, span):
    out = samples.copy()
    weights = defect_span_apply.edge_ramp(span.end - span.start, RATE)
    for channel in span.channels:
        inside = slice(span.start, span.end)
        out[inside, channel] -= weights * 0.5 * samples[inside, channel]
    return out


@pytest.mark.skipif(FFMPEG is None, reason="needs ffmpeg")
@pytest.mark.parametrize(("codec", "subtype", "dtype"), [("pcm_f32le", "FLOAT", "float32"), ("pcm_s16le", "PCM_16", "int16")])
def test_patch_repairs_an_ffmpeg_wav_sample_for_sample(tmp_path, codec, subtype, dtype):
    """The ffmpeg file is patched; every sample matches the intended repair and the subtype is the source's."""
    source, samples = _ffmpeg_wav(tmp_path, codec)
    with sf.SoundFile(str(source)) as probe:
        assert probe.subtype == subtype
    span = defect_span_apply.Span(RATE, 2 * RATE, (1,))
    target = tmp_path / "out.wav"
    assert defect_span_apply.patch(source, target, [span], _half, 100) == 1
    with sf.SoundFile(str(target)) as out:
        assert (out.subtype, out.samplerate, out.channels) == (subtype, RATE, 2)
    written = sf.read(target, dtype=dtype, always_2d=True)[0]
    expected = _expected(samples, span)
    if dtype == "float32":
        np.testing.assert_array_equal(written, expected.astype(np.float32))
    else:
        np.testing.assert_array_equal(written[:, 0], sf.read(source, dtype="int16", always_2d=True)[0][:, 0])
        np.testing.assert_allclose(written[:, 1] / 32768.0, expected[:, 1], atol=1 / 32768.0)


def test_working_copy_is_identical_in_blocks(tmp_path, monkeypatch):
    """The copy written block by block holds the source's exact samples."""
    monkeypatch.setattr(defect_span_apply, "COPY_BLOCK_FRAMES", 7)
    source = tmp_path / "in.wav"
    audio = np.random.default_rng(5).normal(0, 0.1, (100, 2)).astype(np.float32)
    sf.write(source, audio, RATE, subtype="FLOAT")
    copy = tmp_path / "copy.wav"
    with sf.SoundFile(str(source)) as handle:
        defect_span_apply._working_copy(handle, copy)
        assert handle.tell() == 0
    np.testing.assert_array_equal(sf.read(copy, dtype="float32", always_2d=True)[0], audio)


def test_a_removed_partial_does_not_fail_the_file(tmp_path):
    """A stage's partial, removed by its own atomic_target, is no vanished work file while its folder stands."""
    folder = tmp_path / ".temp_work_x" / "buzz_repair"
    folder.mkdir(parents=True)
    partial = folder / f"debuzzed{PARTIAL_MARKER}.wav"
    exc = RuntimeError(f"Error opening {str(partial)!r}: Cannot open file in read/write mode due to string data in header.")
    assert memory_guard.PARTIAL_MARKER == PARTIAL_MARKER
    assert not memory_guard.is_vanished_work_file(exc)
    shutil.rmtree(folder)
    assert memory_guard.is_vanished_work_file(exc)


def test_a_tmpl_stem_is_no_partial(tmp_path):
    """A tape stem holding '.tmp' (show.tmpl) is a work file: its deletion still fails the file."""
    folder = tmp_path / ".temp_work_show.tmpl"
    folder.mkdir()
    gone = folder / "show.tmpl_preconditioned.wav"
    exc = RuntimeError(f"Error opening {str(gone)!r}: System error.")
    assert memory_guard.is_vanished_work_file(exc)
    with pytest.raises(RuntimeError):
        memory_guard.reraise_unrecoverable(exc)
    bare = folder / f"debuzzed{PARTIAL_MARKER}"
    assert not memory_guard.is_vanished_work_file(RuntimeError(f"Error opening {str(bare)!r}: System error."))


def test_a_truncated_working_copy_is_a_stage_failure(tmp_path, monkeypatch):
    """A copy whose header reports another frame count raises a ValueError the stage skips on, not a vanished file."""
    source = tmp_path / ".temp_work_x" / "in.wav"
    source.parent.mkdir()
    sf.write(source, np.zeros((50, 2), np.float32), RATE, subtype="FLOAT")
    monkeypatch.setattr(defect_span_apply.sf, "info", lambda _path: type("Info", (), {"frames": 49})())
    with pytest.raises(defect_span_apply.TruncatedCopyError) as raised:
        defect_span_apply.patch(source, source.parent / "out.wav", [], _half, 0)
    assert isinstance(raised.value, ValueError)
    assert memory_guard.reraise_unrecoverable(raised.value) is None
    assert not (source.parent / "out.wav").exists()
