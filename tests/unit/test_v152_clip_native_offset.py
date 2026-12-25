"""v1.5.2: the native plateau read seeks from the audio stream's first sample, not from the container's start."""

import subprocess

import numpy as np
import pytest
import soundfile as sf

from modules import clip_native
from modules.utils import FFMPEG_BIN

RATE = 44100
OFFSET_S = 1.5


def _offset_source(tmp_path, offset_s=OFFSET_S):
    """A Matroska file whose video starts at 0 and whose FLAC audio (a ramp) starts `offset_s` later."""
    audio = (np.arange(2 * RATE) / (4.0 * RATE)).astype(np.float32)
    wav, mkv = tmp_path / "ramp.wav", tmp_path / "offset.mkv"
    sf.write(str(wav), audio, RATE, subtype="PCM_24")
    video = ["-f", "lavfi", "-i", "color=c=black:s=32x32:r=25:d=4"]
    cmd = [FFMPEG_BIN, "-v", "error", "-y", *video, "-itsoffset", str(offset_s), "-i", str(wav)]
    cmd += ["-map", "0:v", "-map", "1:a", "-c:v", "ffv1", "-c:a", "flac", str(mkv)]
    subprocess.run(cmd, check=True)
    return mkv, sf.read(str(wav), dtype="float32")[0]


def test_the_probe_reads_the_audio_start_against_the_container(tmp_path):
    source, _audio = _offset_source(tmp_path)
    codec, channels, rate, offset = clip_native._probe(source, None)
    assert (codec, channels, rate) == ("flac", 1, RATE)
    assert abs(offset - OFFSET_S) < 0.01


def test_a_shifted_block_decodes_from_the_stream_s_first_sample(tmp_path):
    source, audio = _offset_source(tmp_path)
    offset = clip_native._probe(source, None)[3]
    span = clip_native.shifted([(0.5, 0.5)], offset)[0]
    values = clip_native.decode_channel(source, None, span, 0)
    half = RATE // 2
    expected = audio[half:RATE]
    assert values.size > 0.99 * expected.size
    assert np.max(np.abs(values - expected[: values.size])) < 1e-3
    unshifted = clip_native.decode_channel(source, None, (0.5, 0.5), 0)
    assert unshifted.size < 0.5 * expected.size


@pytest.mark.parametrize("start", [0.0, 0.5, 0.7])
def test_a_block_keeps_the_packet_that_spans_its_start(tmp_path, start):
    """A seek straight to the block lost up to a FLAC packet of it: 2526 samples here at 0.5 s on ffmpeg 9.0.1."""
    source, audio = _offset_source(tmp_path, 0)
    values = clip_native.decode_channel(source, None, (start, 0.5), 0)
    first = round(start * RATE)
    assert values.size == RATE // 2
    assert np.max(np.abs(values - audio[first:][: values.size])) < 1e-3


@pytest.mark.parametrize("start", [0.0, 0.4, 13.0])
def test_a_transport_stream_whose_audio_starts_late_keeps_its_first_second(tmp_path, monkeypatch, start):
    """MPEG-TS counts the output from the first audio sample: a seek before it, then dropping the lead, lost 1 s."""
    audio = np.random.default_rng(1).normal(0, 0.1, (16 * 48000, 2)).astype(np.float32)
    wav, late = tmp_path / "noise.wav", tmp_path / "late.m2ts"
    sf.write(str(wav), audio, 48000, subtype="PCM_16")
    video = ["-f", "lavfi", "-i", "color=c=black:s=32x32:r=25:d=18"]
    cmd = [FFMPEG_BIN, "-v", "error", "-y", *video, "-itsoffset", str(OFFSET_S), "-i", str(wav), "-map", "0:v", "-map", "1:a"]
    subprocess.run([*cmd, "-c:v", "mpeg2video", "-c:a", "pcm_bluray", str(late)], check=True)
    decoded = []
    decode = clip_native.decode_channel
    monkeypatch.setattr(clip_native, "decode_channel", lambda *args: decoded.append(decode(*args)) or decoded[-1])
    monkeypatch.setattr(clip_native, "block_spans", lambda _frames, _rate: [(start, 2.0)])
    clip_native._native_verdict(late, None, len(audio), 48000)
    first = round(start * 48000)
    assert decoded[0].size == 2 * 48000
    assert np.max(np.abs(decoded[0] - audio[first:][: 2 * 48000, 0])) < 1e-3


def test_missing_or_bad_start_times_read_zero():
    assert clip_native.stream_offset(None, None) == 0.0
    assert clip_native.stream_offset("N/A", "0.5") == -0.5
    assert clip_native.stream_offset("1.25", "nan") == 1.25
    assert clip_native.stream_offset("0.750000", "0.250000") == 0.5


def test_a_span_never_moves_before_the_container_start():
    assert clip_native.shifted([(0.0, 1.0), (2.0, 1.0)], -0.5) == [(0.0, 1.0), (1.5, 1.0)]
    assert clip_native.shifted([(1.0, 2.0)], 0.0) == [(1.0, 2.0)]
