"""v1.5.2: the native plateau read seeks from the audio stream's first sample, not from the container's start."""

import subprocess

import numpy as np
import soundfile as sf

from modules import clip_native
from modules.utils import FFMPEG_BIN

RATE = 44100
OFFSET_S = 1.5


def _offset_source(tmp_path):
    """A Matroska file whose video starts at 0 and whose FLAC audio (a ramp) starts `OFFSET_S` later."""
    audio = (np.arange(2 * RATE) / (4.0 * RATE)).astype(np.float32)
    wav, mkv = tmp_path / "ramp.wav", tmp_path / "offset.mkv"
    sf.write(str(wav), audio, RATE, subtype="PCM_24")
    video = ["-f", "lavfi", "-i", "color=c=black:s=32x32:r=25:d=4"]
    cmd = [FFMPEG_BIN, "-v", "error", "-y", *video, "-itsoffset", str(OFFSET_S), "-i", str(wav)]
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


def test_missing_or_bad_start_times_read_zero():
    assert clip_native.stream_offset(None, None) == 0.0
    assert clip_native.stream_offset("N/A", "0.5") == -0.5
    assert clip_native.stream_offset("1.25", "nan") == 1.25
    assert clip_native.stream_offset("0.750000", "0.250000") == 0.5


def test_a_span_never_moves_before_the_container_start():
    assert clip_native.shifted([(0.0, 1.0), (2.0, 1.0)], -0.5) == [(0.0, 1.0), (1.5, 1.0)]
    assert clip_native.shifted([(1.0, 2.0)], 0.0) == [(1.0, 2.0)]
