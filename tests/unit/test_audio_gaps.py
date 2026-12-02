"""A source whose audio timestamps jump is extracted on its own timeline, the gaps as silence."""

import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from modules import audio_gaps, processing, utils
from modules.ear import audio_io

RATE = 48000


def _available(binary):
    return shutil.which(binary) is not None or Path(binary).is_file()


needs_ffmpeg = pytest.mark.skipif(
    not (_available(utils.FFMPEG_BIN) and _available(utils.FFPROBE_BIN)), reason="needs the ffmpeg and ffprobe binaries"
)


def _gapped_aac(path):
    """2 s of 440 Hz AAC in Matroska whose packets from 1 s on are stamped 1 s later: a 1 s gap."""
    cmd = [
        utils.FFMPEG_BIN,
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"sine=f=440:r={RATE}:d=2",
        "-c:a",
        "aac",
        "-bsf:a",
        f"setts=ts=TS+if(gte(TS\\,{RATE})\\,{RATE}\\,0)",
        str(path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return path


def _extract(video, tmp_path):
    """The extraction's first channel and its rate (the pipeline's rate, not the source's)."""
    output = tmp_path / "original.wav"
    with patch.object(processing._source_checks, "require_audio_stream"):
        processing._extract_audio_step(video, output)
    audio, rate = sf.read(str(output), always_2d=True)
    return audio[:, 0], rate


def _span(audio, rate, start, end):
    """The samples between two times in seconds."""
    first, last = int(start * rate), int(end * rate)
    return audio[first:last]


@needs_ffmpeg
def test_probe_finds_the_one_second_gap(tmp_path):
    """The packets from 1 s on are stamped 1 s later, and the probe reads that one jump."""
    base, packets = audio_gaps._packets(_gapped_aac(tmp_path / "gapped.mkv"))
    gaps = audio_gaps.find_gaps(base, packets)
    assert len(gaps) == 1
    assert gaps[0] == pytest.approx((1.0, 2.0), abs=0.03)


@needs_ffmpeg
def test_gapped_aac_is_extracted_on_its_timeline_with_silence_in_the_gap(tmp_path):
    """The length reaches the last packet's end and the gap is silence between two tones."""
    video = _gapped_aac(tmp_path / "gapped.mkv")
    base, packets = audio_gaps._packets(video)
    gap_start, gap_end = audio_gaps.find_gaps(base, packets)[0]
    audio, rate = _extract(video, tmp_path)
    # The encoder's priming frame (1024 samples) stays in the decode, as it does without a gap.
    assert len(audio) / rate == pytest.approx(sum(packets[-1]) * base, abs=0.03)
    assert np.max(np.abs(_span(audio, rate, gap_start + 0.05, gap_end - 0.05))) < 1e-4
    levels = [np.sqrt(np.mean(_span(audio, rate, *span) ** 2)) for span in ((0.2, 0.9), (2.1, 2.9))]
    assert min(levels) > 0.05


@needs_ffmpeg
def test_gap_free_source_takes_no_filter(tmp_path):
    """Contiguous packets keep the plain extraction."""
    video = tmp_path / "plain.mkv"
    subprocess.run(
        [utils.FFMPEG_BIN, "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=2", "-c:a", "aac", str(video)],
        check=True,
        capture_output=True,
    )
    assert not audio_gaps.gap_filter_args(video)


def test_parse_reads_the_time_base_and_skips_unstamped_packets():
    """N/A timestamps are dropped and packets come out in pts order."""
    base, packets = audio_gaps._parse("1/1000\n21,21\n0,21\nN/A,21\n")
    assert base == 0.001
    assert packets == [(0, 21), (21, 21)]


def test_find_gaps_needs_a_time_base_and_a_jump_over_the_minimum():
    """No time base reads no gap; a jump of 79 ms is jitter, 179 ms a gap."""
    assert not audio_gaps.find_gaps(None, [(0, 21), (5000, 21)])
    assert not audio_gaps.find_gaps(0.001, [(0, 21), (100, 21)])
    assert audio_gaps.find_gaps(0.001, [(0, 21), (200, 21)]) == [(0.021, 0.2)]


def test_gap_filter_args_names_the_filter_on_a_gap_and_nothing_when_the_probe_fails():
    """A failed probe keeps the plain extraction."""
    with patch.object(audio_gaps, "_packets", return_value=(0.001, [(0, 21), (3000, 21)])):
        assert audio_gaps.gap_filter_args("x.mkv") == ["-af", audio_gaps.GAP_FILL_FILTER]
    with patch.object(audio_gaps, "_packets", side_effect=OSError):
        assert not audio_gaps.gap_filter_args("x.mkv")


@needs_ffmpeg
def test_ear_decodes_a_gapped_source_on_its_timeline(tmp_path):
    """The ear's own decode reaches the last packet's end, as the restoration's extraction does."""
    video = _gapped_aac(tmp_path / "gapped.mkv")
    base, packets = audio_gaps._packets(video)
    info = sf.info(str(audio_io.extract_wav(video, tmp_path / "cache")))
    assert info.frames / info.samplerate == pytest.approx(sum(packets[-1]) * base, abs=0.03)
