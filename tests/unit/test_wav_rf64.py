"""WAV intermediates past 4 GiB: an ffmpeg WAV writer carries `-rf64 auto` only when its output may pass 4 GiB,
soundfile writers pick RF64 past the limit, and cathar is handed plain RIFF in and RF64 out
(`modules/wav_rf64.py`, `modules/cathar_wav.py`)."""

import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from modules import cathar_wav, filters, processing, utils, wav_rf64
from modules.ear import audio_io

RF64 = list(wav_rf64.RF64_AUTO_ARGS)


def _has_rf64_auto(cmd):
    return any([first, second] == RF64 for first, second in zip(cmd, cmd[1:]))


def test_sf_format_keeps_wav_under_the_limit_and_takes_rf64_past_it():
    assert wav_rf64.sf_format(48000 * 3600 * 3, 2) == "WAV"
    assert wav_rf64.sf_format(48000 * 12960, 2) == "RF64"


def test_sf_format_switches_at_44_1_khz_between_3_3_and_3_4_hours():
    assert wav_rf64.sf_format(44100 * 3600 * 3.3, 2) == "WAV"
    assert wav_rf64.sf_format(44100 * 3600 * 3.4, 2) == "RF64"
    assert wav_rf64.sf_format(48000 * 12960, 2, "PCM_16") == "WAV"
    assert wav_rf64.sf_format(48000 * 12960, 1) == "WAV"


LONG = (4.0 * 3600, 2)
SHORT = (3600.0, 2)


def _probe_as(monkeypatch, result):
    def fake(_source, _ffprobe):
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(wav_rf64, "_probe_seconds_channels", fake)


def test_ffmpeg_rf64_args_none_for_a_small_output(monkeypatch):
    _probe_as(monkeypatch, SHORT)
    assert wav_rf64.ffmpeg_rf64_args("in.mkv", 44100, "ffprobe") == ()


def test_ffmpeg_rf64_args_auto_for_a_long_output(monkeypatch):
    _probe_as(monkeypatch, LONG)
    assert wav_rf64.ffmpeg_rf64_args("in.mkv", 44100, "ffprobe") == wav_rf64.RF64_AUTO_ARGS


def test_ffmpeg_rf64_args_counts_mono_as_stereo_and_follows_the_rate(monkeypatch):
    _probe_as(monkeypatch, (3.3 * 3600, 1))
    assert wav_rf64.ffmpeg_rf64_args("in.wav", 44100, "ffprobe") == ()
    assert wav_rf64.ffmpeg_rf64_args("in.wav", 48000, "ffprobe") == wav_rf64.RF64_AUTO_ARGS


def test_ffmpeg_rf64_args_auto_when_the_probe_fails(monkeypatch):
    _probe_as(monkeypatch, subprocess.CalledProcessError(1, "ffprobe"))
    assert wav_rf64.ffmpeg_rf64_args("in.mkv", 44100, "ffprobe") == wav_rf64.RF64_AUTO_ARGS


def test_probe_reads_the_widest_and_longest_audio_stream(monkeypatch):
    out = b'{"streams": [{"channels": 2, "duration": "10.0"}, {"channels": 6, "duration": "12.5"}], "format": {"duration": "13"}}'
    seen = []
    monkeypatch.setattr(wav_rf64.subprocess, "check_output", lambda cmd, **_k: seen.append(cmd) or out)
    assert wav_rf64._probe_seconds_channels("in.mkv", "ffprobe") == (12.5, 6)
    assert "a:0" not in seen[0]


def test_probe_falls_back_to_the_container_duration(monkeypatch):
    out = b'{"streams": [{"channels": 2}, {"channels": 6, "duration": "N/A"}], "format": {"duration": "13.0"}}'
    monkeypatch.setattr(wav_rf64.subprocess, "check_output", lambda *_a, **_k: out)
    assert wav_rf64._probe_seconds_channels("in.mkv", "ffprobe") == (13.0, 6)


def test_filter_step_probes_once_across_retries(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(filters, "ffmpeg_rf64_args", lambda *_a: calls.append(1) or ())

    def retry(build_cmd, threads, **_kw):
        for count in (threads, 2, 1):
            build_cmd(count)

    monkeypatch.setattr(filters, "attempt_cpu_run_with_retry", retry)
    with pytest.raises(RuntimeError):
        filters._run_ffmpeg_filter_step(tmp_path / "in.wav", tmp_path / "out.wav", "anull", "x", "x", "bad")
    assert len(calls) == 1


@pytest.mark.parametrize(("probe", "expected"), [(LONG, True), (SHORT, False)])
def test_filter_command_rf64_follows_the_length(monkeypatch, probe, expected):
    _probe_as(monkeypatch, probe)
    assert _has_rf64_auto(filters._build_filter_audio_cmd("in.wav", "out.wav", "anull", 2)) is expected


@pytest.mark.parametrize(("probe", "expected"), [(LONG, True), (SHORT, False)])
def test_processing_filter_render_rf64_follows_the_length(tmp_path, monkeypatch, probe, expected):
    _probe_as(monkeypatch, probe)
    seen = []
    monkeypatch.setattr(processing, "run_command_with_progress", lambda cmd, **_kw: seen.append(cmd))
    try:
        processing._run_dsp_filter_file(tmp_path / "in.wav", tmp_path / "out.wav", "anull", "Filter", None)
    except (RuntimeError, OSError):
        pass
    assert seen and _has_rf64_auto(seen[0]) is expected


@pytest.mark.parametrize(("probe", "expected"), [(LONG, True), (SHORT, False)])
def test_extraction_rf64_follows_the_length(tmp_path, monkeypatch, probe, expected):
    _probe_as(monkeypatch, probe)
    seen = []

    def fake_retry(build, threads, **_kw):
        seen.append(build(threads))

    monkeypatch.setattr(processing, "attempt_cpu_run_with_retry", fake_retry)
    monkeypatch.setattr(processing._source_checks, "require_audio_stream", lambda _p: None)
    monkeypatch.setattr(processing._audio_gaps, "gap_filter_args", lambda _p: [])
    monkeypatch.setattr(processing, "_publish_extraction", lambda *_a: None)
    processing._extract_audio_step(tmp_path / "in.mkv", tmp_path / "original.wav")
    assert seen and _has_rf64_auto(seen[0]) is expected


@pytest.mark.parametrize(("probe", "expected"), [(LONG, True), (SHORT, False)])
def test_ear_decode_rf64_follows_the_length(tmp_path, monkeypatch, probe, expected):
    _probe_as(monkeypatch, probe)
    source = tmp_path / "clip.mkv"
    source.write_bytes(b"x")
    seen = []

    def fake_run(cmd, **_kw):
        seen.append(cmd)
        Path(cmd[-1]).write_bytes(b"RIFF")

    monkeypatch.setattr(audio_io, "_cached_gap_fill", lambda *_a: [])
    monkeypatch.setattr(audio_io.subprocess, "run", fake_run)
    audio_io.extract_wav(source, tmp_path / "cache")
    assert seen and _has_rf64_auto(seen[0]) is expected


def _write_wav(path, frames=480, channels=2, fmt="WAV"):
    audio = np.linspace(-0.5, 0.5, frames * channels, dtype=np.float32).reshape(frames, channels)
    sf.write(str(path), audio, 48000, subtype="FLOAT", format=fmt)
    return audio


def test_header_helpers_read_riff_and_rf64(tmp_path):
    plain, wide = tmp_path / "plain.wav", tmp_path / "wide.wav"
    _write_wav(plain)
    _write_wav(wide, fmt="RF64")
    assert not wav_rf64.is_rf64(plain) and wav_rf64.is_rf64(wide)
    assert wav_rf64.frames_on_disk(plain) == 480 == wav_rf64.frames_on_disk(wide)
    assert not wav_rf64.is_oversize(plain)


def test_frames_on_disk_ignores_a_wrapped_data_size(tmp_path):
    path = tmp_path / "wrapped.wav"
    _write_wav(path)
    offset, _align = wav_rf64.data_layout(path)
    raw = bytearray(path.read_bytes())
    size_at = offset - 4
    raw[size_at:offset] = struct.pack("<I", 8)
    path.write_bytes(bytes(raw))
    assert sf.info(str(path)).frames == 1
    assert wav_rf64.frames_on_disk(path) == 480


def test_data_layout_refuses_a_file_without_data_or_fmt(tmp_path):
    no_data = tmp_path / "no_data.wav"
    no_data.write_bytes(b"RIFF\x04\x00\x00\x00WAVE")
    with pytest.raises(ValueError, match="no data chunk"):
        wav_rf64.data_layout(no_data)
    no_fmt = tmp_path / "no_fmt.wav"
    no_fmt.write_bytes(b"RIFF\x0c\x00\x00\x00WAVEdata\x00\x00\x00\x00")
    with pytest.raises(ValueError, match="no fmt chunk"):
        wav_rf64.frames_on_disk(no_fmt)


def test_save_audio_atomic_keeps_small_files_byte_identical(tmp_path):
    reference, saved = tmp_path / "ref.wav", tmp_path / "saved.wav"
    audio = _write_wav(reference, frames=48000)
    assert utils._save_audio_atomic(saved, audio, 48000)
    assert saved.read_bytes() == reference.read_bytes()


def test_cathar_files_leaves_plain_small_files_alone(tmp_path, monkeypatch):
    source, out = tmp_path / "in.wav", tmp_path / "out.wav"
    _write_wav(source)
    _write_wav(out)
    monkeypatch.setattr(cathar_wav, "_copy", lambda *_a: pytest.fail("no copy expected"))
    with cathar_wav.cathar_files(source, out) as readable:
        assert readable == source


def _fake_copy(source, target, input_args, rf64_mode):
    """ffmpeg's stream copy: the samples as they are, in the requested container."""
    with sf.SoundFile(str(source)) as reader:
        frames = wav_rf64.frames_on_disk(source) if input_args else reader.frames
        audio = reader.read(dtype="float32", always_2d=True)
    padded = np.zeros((frames, audio.shape[1]), dtype=np.float32)
    padded[: len(audio)] = audio[:frames]
    sf.write(str(target), padded, 48000, subtype="FLOAT", format="RF64" if rf64_mode == "auto" else "WAV")


def test_cathar_files_hands_cathar_a_plain_copy_of_rf64(tmp_path, monkeypatch):
    source = tmp_path / "in.wav"
    _write_wav(source, fmt="RF64")
    monkeypatch.setattr(cathar_wav, "_copy", _fake_copy)
    with cathar_wav.cathar_files(source) as readable:
        assert readable != source and not wav_rf64.is_rf64(readable)
        copy = readable
    assert not copy.exists()


def test_cathar_files_removes_the_copy_and_skips_widen_on_failure(tmp_path, monkeypatch):
    source, out = tmp_path / "in.wav", tmp_path / "out.wav"
    _write_wav(source, fmt="RF64")
    monkeypatch.setattr(cathar_wav, "_copy", _fake_copy)
    monkeypatch.setattr(cathar_wav, "widen", lambda _p: pytest.fail("no widen after a failure"))
    with pytest.raises(RuntimeError), cathar_wav.cathar_files(source, out) as readable:
        copy = readable
        raise RuntimeError("cathar failed")
    assert not copy.exists()


def test_widen_rewrites_an_oversize_wrapped_file_as_rf64(tmp_path, monkeypatch):
    path = tmp_path / "out.wav"
    _write_wav(path)
    offset, _align = wav_rf64.data_layout(path)
    raw = bytearray(path.read_bytes())
    size_at = offset - 4
    raw[size_at:offset] = struct.pack("<I", 8)
    path.write_bytes(bytes(raw))
    monkeypatch.setattr(cathar_wav, "is_oversize", lambda _p: True)
    monkeypatch.setattr(cathar_wav, "_copy", _fake_copy)
    assert cathar_wav.widen(path) == path
    assert wav_rf64.is_rf64(path) and sf.info(str(path)).frames == 480
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.wav"]


def test_widen_refuses_a_rewrite_that_loses_frames(tmp_path, monkeypatch):
    path = tmp_path / "out.wav"
    _write_wav(path)
    monkeypatch.setattr(cathar_wav, "is_oversize", lambda _p: True)

    def short_copy(source, target, _args, _mode):
        sf.write(str(target), np.zeros((10, 2), dtype=np.float32), 48000, subtype="FLOAT", format="RF64")

    monkeypatch.setattr(cathar_wav, "_copy", short_copy)
    with pytest.raises(RuntimeError, match="RF64 rewrite holds 10 frames"):
        cathar_wav.widen(path)
    assert not wav_rf64.is_rf64(path) and sorted(p.name for p in tmp_path.iterdir()) == ["out.wav"]


def test_widen_leaves_small_missing_and_rf64_files(tmp_path, monkeypatch):
    monkeypatch.setattr(cathar_wav, "_copy", lambda *_a: pytest.fail("no copy expected"))
    small, wide = tmp_path / "small.wav", tmp_path / "wide.wav"
    _write_wav(small)
    _write_wav(wide, fmt="RF64")
    assert cathar_wav.widen(small) == small
    assert cathar_wav.widen(tmp_path / "missing.wav") == tmp_path / "missing.wav"
    monkeypatch.setattr(cathar_wav, "is_oversize", lambda _p: True)
    assert cathar_wav.widen(wide) == wide


def test_copy_runs_ffmpeg_stream_copy_with_the_mode(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(cathar_wav.subprocess, "run", lambda cmd, **_kw: seen.append(cmd))
    target = cathar_wav.plain_copy(tmp_path / "in.wav")
    assert target.parent == tmp_path and target.name.startswith("in.riff.") and target.suffix == ".wav"
    cmd = seen[0]
    assert cmd[cmd.index("-c:a") + 1] == "copy" and cmd[cmd.index("-rf64") + 1] == "never"
    cathar_wav._copy(tmp_path / "a.wav", tmp_path / "b.wav", ("-ignore_length", "1"), "auto")
    assert seen[1][seen[1].index("-rf64") + 1] == "auto" and "-ignore_length" in seen[1]


@pytest.mark.skipif(not shutil.which(utils.FFMPEG_BIN or ""), reason="ffmpeg is not installed")
def test_real_ffmpeg_rf64_auto_keeps_samples_and_plain_wav_layout(tmp_path):
    source, auto = tmp_path / "src.wav", tmp_path / "auto.wav"
    audio = _write_wav(source)
    cmd = [utils.FFMPEG_BIN, "-y", "-v", "error", "-i", str(source), "-c:a", "pcm_f32le", *RF64, str(auto)]
    subprocess.run(cmd, check=True)
    assert auto.read_bytes()[:4] == b"RIFF"
    np.testing.assert_array_equal(sf.read(str(auto), dtype="float32")[0], audio)


def test_plain_copy_names_are_unique_per_call(tmp_path, monkeypatch):
    monkeypatch.setattr(cathar_wav.subprocess, "run", lambda *_a, **_kw: None)
    first, second = cathar_wav.plain_copy(tmp_path / "in.wav"), cathar_wav.plain_copy(tmp_path / "in.wav")
    assert first != second


@pytest.mark.parametrize("error", [subprocess.CalledProcessError(1, "ffmpeg"), subprocess.TimeoutExpired("ffmpeg", 1)])
def test_plain_copy_removes_a_partial_copy_when_ffmpeg_fails(tmp_path, monkeypatch, error):
    source = tmp_path / "in.wav"
    _write_wav(source, fmt="RF64")

    def partial_then_fail(_source, target, _args, _mode):
        target.write_bytes(b"part of a copy")
        raise error

    monkeypatch.setattr(cathar_wav, "_copy", partial_then_fail)
    with pytest.raises(type(error)), cathar_wav.cathar_files(source):
        pytest.fail("no body without a copy")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in.wav"]


def test_blend_writer_sizes_its_container_in_samples_not_stft_frames(tmp_path, monkeypatch):
    """`_write_blend` used to size the container on the STFT frame count (~length/1024), so it never chose RF64."""
    from modules import blend_weights

    seen = []

    def spy(frames, channels, subtype="FLOAT"):
        seen.append(wav_rf64.sf_format(frames, channels, subtype))
        return "WAV"

    length = 44100
    monkeypatch.setattr(wav_rf64, "RIFF_SIZE_MAX", length * 2 * 4 // 2)
    monkeypatch.setattr(wav_rf64, "HEADER_ROOM", 0)
    monkeypatch.setattr(blend_weights, "sf_format", spy)
    monkeypatch.setattr(blend_weights, "_recording_statistics", lambda *_a: None)
    monkeypatch.setattr(blend_weights, "_blend_block", lambda *_a: None)
    assert blend_weights._write_blend((None, None), 44100, length, 2, object(), tmp_path / "blend.wav") is None
    assert seen == ["RF64"]


@pytest.mark.parametrize(("name", "expected"), [("out.wav", "WAV"), ("out.WAV", "WAV"), ("out.flac", None)])
def test_save_audio_atomic_names_the_container_only_for_wav(tmp_path, monkeypatch, name, expected):
    seen = []
    monkeypatch.setattr(utils.sf, "write", lambda *_a, **kw: seen.append(kw.get("format")))
    monkeypatch.setattr(utils, "_replace_with_valid_audio", lambda *_a: True)
    assert utils._save_audio_atomic(str(tmp_path / name), np.zeros((10, 2), dtype=np.float32), 44100, subtype="FLOAT")
    assert seen == [expected]


def test_probe_refuses_an_option_shaped_path(monkeypatch):
    """The ffprobe argument is checked inline: a value that would read as an option never reaches the command."""
    monkeypatch.setattr(wav_rf64, "absolute", lambda _value: "-f")
    with pytest.raises(ValueError):
        wav_rf64._probe_seconds_channels("x.wav", "ffprobe")
