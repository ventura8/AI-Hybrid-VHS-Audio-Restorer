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
    base, packets = audio_gaps._packets(_gapped_aac(tmp_path / "gapped.mkv"), "a:0")
    gaps = audio_gaps.find_gaps(base, packets)
    assert len(gaps) == 1
    assert gaps[0] == pytest.approx((1.0, 2.0), abs=0.03)


@needs_ffmpeg
def test_gapped_aac_is_extracted_on_its_timeline_with_silence_in_the_gap(tmp_path):
    """The length reaches the last packet's end and the gap is silence between two tones."""
    video = _gapped_aac(tmp_path / "gapped.mkv")
    base, packets = audio_gaps._packets(video, "a:0")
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
    """N/A pts are dropped, an N/A duration kept as None, and packets stay in stream order."""
    base, packets = audio_gaps._parse("\n".join(["1/1000", "21,21", "0,21", "N/A,21", "42,N/A"]))
    assert base == 0.001
    assert packets == [(21, 21), (0, 21), (42, None)]


def test_find_gaps_needs_a_time_base_and_a_jump_over_the_minimum():
    """No time base reads no gap; a jump of 79 ms is jitter, 179 ms a gap."""
    assert not audio_gaps.find_gaps(None, [(0, 21), (5000, 21)])
    assert not audio_gaps.find_gaps(0.001, [(0, 21), (100, 21)])
    assert audio_gaps.find_gaps(0.001, [(0, 21), (200, 21)]) == [(0.021, 0.2)]


def test_gap_filter_args_names_the_filter_on_a_gap_and_nothing_when_the_probe_fails():
    """A failed probe keeps the plain extraction."""
    with (
        patch.object(audio_gaps, "default_audio_stream", return_value=2),
        patch.object(audio_gaps, "_packets", return_value=(0.001, [(0, 21), (3000, 21)])) as packets,
    ):
        assert audio_gaps.gap_filter_args("x.mkv") == ["-af", audio_gaps.GAP_FILL_FILTER]
    assert packets.call_args.args == ("x.mkv", "2")


def test_a_failed_probe_warns_and_keeps_the_plain_extraction():
    """An ffprobe that cannot run is a WARNING and no filter."""
    with patch.object(audio_gaps.subprocess, "run", side_effect=OSError("gone")), patch.object(audio_gaps, "log_msg") as log:
        assert not audio_gaps.gap_filter_args("x.mkv")
    assert "WARNING" in log.call_args.args[0]


def test_an_unreadable_probe_warns():
    """A probe whose output does not parse is a WARNING and no filter."""
    with (
        patch.object(audio_gaps, "default_audio_stream", return_value=None),
        patch.object(audio_gaps, "_packets", side_effect=ValueError("bad")),
        patch.object(audio_gaps, "log_msg") as log,
    ):
        assert not audio_gaps.gap_filter_args("x.mkv")
    assert "unreadable" in log.call_args.args[0]


def test_a_non_zero_probe_exit_warns_and_reads_nothing():
    """An ffprobe that exits non-zero is a WARNING and no packets, not a silent empty list."""
    done = subprocess.CompletedProcess([], 1, stdout=b"", stderr=b"")
    with patch.object(audio_gaps.subprocess, "run", return_value=done), patch.object(audio_gaps, "log_msg") as log:
        assert audio_gaps._packets("x.mkv", "a:0") == (None, [])
    assert "exited 1" in log.call_args.args[0]


def test_a_probe_timeout_warns():
    """A timed-out probe is a WARNING too."""
    with (
        patch.object(audio_gaps.subprocess, "run", side_effect=subprocess.TimeoutExpired("ffprobe", 1)),
        patch.object(audio_gaps, "log_msg") as log,
    ):
        assert audio_gaps.default_audio_stream("x.mkv") is None
    assert "timed out after 600 s" in log.call_args.args[0]


def test_default_audio_stream_follows_ffmpeg_automatic_pick():
    """Most channels wins, a default-flagged stream beats more channels, the first wins a tie."""
    cases = [
        (["1,2,0", "2,6,0"], 2),
        (["1,2,1", "2,6,0"], 1),
        (["1,2,0", "2,2,0"], 1),
        (["3,2,1", "4,2,1"], 3),
        (["garbage"], None),
        # A channel count ffprobe cannot read counts 0, as in map_auto_audio, rather than dropping the stream.
        (["1,N/A,0"], 1),
        (["1,N/A,0", "2,1,0"], 2),
        (["1,N/A,1", "2,6,0"], 1),
        (["N/A,2,0", "2,1,0"], 2),
    ]
    for rows, expected in cases:
        done = subprocess.CompletedProcess([], 0, stdout="\n".join(rows).encode(), stderr=b"")
        with patch.object(audio_gaps.subprocess, "run", return_value=done):
            assert audio_gaps.default_audio_stream("x.mkv") == expected


def test_a_pts_reset_is_two_runs_not_a_gap():
    """A stream whose pts restarts at 0 reads no gap across the reset, and the gaps inside each run still read."""
    packets = [(0, 21), (21, 21), (42, 21), (0, 21), (21, 21), (500, 21)]
    assert audio_gaps.find_gaps(0.001, packets) == [(0.042, 0.5)]
    big_jump_back = [(100000, 21), (100021, 21), (5, 21), (26, 21)]
    assert not audio_gaps.find_gaps(0.001, big_jump_back)


def test_reordering_within_a_packet_is_sorted_not_split():
    """A packet a few ticks early (a reorder) stays in its run."""
    assert not audio_gaps.find_gaps(0.001, [(0, 21), (42, 21), (21, 21), (63, 21)])


def test_a_packet_without_a_duration_opens_no_gap():
    """A packet without a duration reaches the next one; its successors are still read."""
    assert not audio_gaps.find_gaps(0.001, [(0, 21), (21, None), (900, 21)])
    assert audio_gaps.find_gaps(0.001, [(0, None), (21, 21), (500, 21)]) == [(0.042, 0.5)]


def test_hard_only_adds_min_comp():
    """Both thresholds must admit a half-second gap, while jitter below the hard threshold stays untouched."""
    assert audio_gaps.fill_filter() == audio_gaps.GAP_FILL_FILTER
    assert audio_gaps.GAP_FILL_FILTER == "aresample=async=1:min_hard_comp=0.1"
    with patch.dict(audio_gaps.CONFIG, {"audio_gap_fill_hard_only": True}):
        assert audio_gaps.fill_filter() == "aresample=async=1:min_hard_comp=0.1:min_comp=0.1"
        with (
            patch.object(audio_gaps, "default_audio_stream", return_value=1),
            patch.object(audio_gaps, "_packets", return_value=(0.001, [(0, 21), (521, 21)])),
        ):
            assert audio_gaps.gap_filter_args("x.mkv") == ["-af", audio_gaps.HARD_ONLY_FILTER]


@needs_ffmpeg
def test_ear_decodes_a_gapped_source_on_its_timeline(tmp_path):
    """The ear's own decode reaches the last packet's end, as the restoration's extraction does."""
    video = _gapped_aac(tmp_path / "gapped.mkv")
    base, packets = audio_gaps._packets(video, "a:0")
    info = sf.info(str(audio_io.extract_wav(video, tmp_path / "cache")))
    assert info.frames / info.samplerate == pytest.approx(sum(packets[-1]) * base, abs=0.03)


def test_ear_cache_key_names_the_version_and_the_fill():
    """The cache name carries the version, which fill ran and the fill parameters' hash."""
    params = audio_gaps.params_tag()
    assert audio_io._fill_tag([]) == f"v{audio_io.EXTRACT_CACHE_VERSION}nofill{params}"
    assert audio_io._fill_tag(["-af", audio_gaps.GAP_FILL_FILTER]) == f"v{audio_io.EXTRACT_CACHE_VERSION}fill{params}"
    assert audio_io._fill_tag(["-af", audio_gaps.HARD_ONLY_FILTER]).endswith(f"hardfill{params}")


@pytest.mark.parametrize(
    "name, value",
    [("GAP_MIN_S", 0.2), ("HARD_ONLY_MIN_COMP_S", 2.0), ("GAP_FILL_FILTER", "aresample=async=1"), ("HARD_ONLY_FILTER", "x")],
)
def test_any_fill_parameter_change_renames_the_cache(name, value):
    """Every gap-fill parameter is in the cache tag, so changing one never reuses an older WAV."""
    before = audio_io._fill_tag([])
    with patch.object(audio_gaps, name, value):
        assert audio_io._fill_tag([]) != before
    assert audio_io._fill_tag([]) == before


def test_a_cache_hit_runs_no_probe(tmp_path):
    """The probe's verdict is memoised on the source's path, size and mtime: the second call runs no ffprobe."""
    source = tmp_path / "src.mkv"
    source.write_bytes(b"not media")
    cache = tmp_path / "cache"
    with (
        patch.object(audio_gaps, "probe_gaps", return_value=True) as probe,
        patch.object(audio_io, "ffmpeg_rf64_args", return_value=()),
        patch.object(audio_io.subprocess, "run", side_effect=lambda cmd, **_kw: Path(cmd[-1]).write_bytes(b"RIFF")),
    ):
        first = audio_io.extract_wav(source, cache)
        second = audio_io.extract_wav(source, cache)
    assert first == second
    assert first.name.endswith(f"fill{audio_gaps.params_tag()}.wav")
    assert probe.call_count == 1
    assert probe.call_args.kwargs == {"stream": "a:0"}


def _fill_after_bad_memo(memo, bad, source, cache):
    """The gap fill read after `memo` was overwritten with `bad` (which must make it probe again)."""
    memo.write_text(bad, encoding="utf-8")
    return audio_io._cached_gap_fill(source, "k1", cache)


def test_a_changed_source_probes_again(tmp_path):
    """A new size or mtime is a new key, so the probe runs again."""
    source = tmp_path / "src.mkv"
    source.write_bytes(b"not media")
    cache = tmp_path / "cache"
    cache.mkdir()
    with patch.object(audio_gaps, "probe_gaps", return_value=False) as probe:
        assert audio_io._cached_gap_fill(source, "k1", cache) == []
        assert audio_io._cached_gap_fill(source, "k2", cache) == []
    assert probe.call_count == 2


def test_a_bad_memo_probes_again(tmp_path):
    """An unreadable or mistyped memo is probed again rather than trusted."""
    source = tmp_path / "src.mkv"
    source.write_bytes(b"not media")
    cache = tmp_path / "cache"
    cache.mkdir()
    with patch.object(audio_gaps, "probe_gaps", return_value=False) as probe:
        memo = cache / f"k1_{audio_gaps.params_tag()}.gapprobe.json"
        fills = [_fill_after_bad_memo(memo, bad, source, cache) for bad in ("not json", '{"gapped": "yes"}', "[1]")]
    assert fills == [[], [], []]
    assert probe.call_count == 3
    assert audio_io._read_memo(cache / "missing.json") is None


def test_ear_cache_writes_atomically(tmp_path):
    """A failed decode leaves no WAV behind, and the probe reads the stream the ear decodes."""
    source = tmp_path / "src.mkv"
    source.write_bytes(b"not media")

    def half_write(cmd, **_kwargs):
        Path(cmd[-1]).write_bytes(b"RIFF partial")
        raise subprocess.CalledProcessError(1, cmd)

    with (
        patch.object(audio_gaps, "probe_gaps", return_value=False) as probe,
        patch.object(audio_io.subprocess, "run", side_effect=half_write),
        pytest.raises(subprocess.CalledProcessError),
    ):
        audio_io.extract_wav(source, tmp_path / "cache")
    assert probe.call_args.kwargs == {"stream": "a:0"}
    assert not list((tmp_path / "cache").glob("*.wav"))


def test_a_failed_probe_is_not_memoised_and_a_later_success_is(tmp_path):
    """A failed probe extracts unfilled and writes no memo; the next call probes again and memoises its verdict."""
    source = tmp_path / "src.mkv"
    source.write_bytes(b"not media")
    cache = tmp_path / "cache"
    cache.mkdir()
    memo = cache / f"k1_{audio_gaps.params_tag()}.gapprobe.json"
    with patch.object(audio_gaps, "probe_gaps", side_effect=[None, True]) as probe:
        fills = [audio_io._cached_gap_fill(source, "k1", cache)]
        memo_after_failure = memo.exists()
        fills += [audio_io._cached_gap_fill(source, "k1", cache) for _ in range(2)]
    assert (fills, memo_after_failure, probe.call_count) == (
        [[], ["-af", audio_gaps.fill_filter()], ["-af", audio_gaps.fill_filter()]],
        False,
        2,
    )
    assert audio_io._read_memo(memo) is True
    assert not list(cache.glob("*.tmp*"))


def test_probe_gaps_tells_unreadable_from_gap_free():
    """A non-zero exit reads None (has_gaps still False, the restorer's decision); a clean read reads False."""
    with patch.object(audio_gaps, "_packets", return_value=(None, [])), patch.object(audio_gaps, "log_msg"):
        assert audio_gaps.probe_gaps("x.mkv", "a:0") is None
        assert audio_gaps.has_gaps("x.mkv", "a:0") is False
    with patch.object(audio_gaps, "_packets", return_value=(0.001, [(0, 1024), (1024, 1024)])):
        assert audio_gaps.probe_gaps("x.mkv", "a:0") is False
    with patch.object(audio_gaps, "_packets", side_effect=ValueError("bad")), patch.object(audio_gaps, "log_msg"):
        assert audio_gaps.probe_gaps("x.mkv", "a:0") is None
