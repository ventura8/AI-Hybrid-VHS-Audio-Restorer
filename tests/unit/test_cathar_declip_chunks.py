"""Where cathar's declip may cut a file in time: on SPADE's 256-sample grid, 1 s clear of clipping in every channel."""

import numpy as np
import pytest
import soundfile as sf

from modules import cathar_declip_chunks as chunks
from modules import cathar_declip_confined

RATE = 1000


def _audio(seconds, clipped=(), channel=0, channels=2):
    audio = np.zeros((seconds * RATE, channels), dtype=np.float32)
    for index in clipped:
        audio[index, channel] = -0.99
    return audio


def test_clipped_indices_reads_both_polarities_and_every_channel():
    audio = _audio(5, clipped=[10, 30])
    audio[20, 1] = 0.95
    audio[40, 1] = 0.94
    assert chunks.clipped_indices(audio, 0.95).tolist() == [10, 20, 30]


def test_every_cut_is_a_multiple_of_256_from_the_file_start():
    audio = _audio(120)
    cuts = chunks.plan_cuts(audio, RATE, 0.95, 10.0)
    assert cuts
    assert all(cut % chunks.GRID == 0 for cut in cuts)
    targets = range(10 * RATE, 120 * RATE, 10 * RATE)
    assert len(cuts) == len(targets)
    assert all(abs(cut - target) <= chunks.GRID // 2 for cut, target in zip(cuts, targets))


def test_a_cut_keeps_one_second_clear_of_clipping():
    audio = _audio(60, clipped=[10_000], channel=1)
    cuts = chunks.plan_cuts(audio, RATE, 0.95, 10.0)
    first = cuts[0]
    assert abs(first - 10_000) > chunks.GUARD_S * RATE
    assert first % chunks.GRID == 0
    # The nearest safe multiple of 256 to the 10 s target: 11008 (1008 past the clip); 8960 sits 1040 before it.
    assert first == 11008


def test_no_cut_where_clipping_fills_the_search_window():
    audio = _audio(40, clipped=range(5_000, 16_000, 500))
    cuts = chunks.plan_cuts(audio, RATE, 0.95, 10.0)
    assert all(not 5_000 - RATE <= cut <= 15_500 + RATE for cut in cuts)
    assert 10 * RATE not in cuts
    assert len(cuts) == 2


def test_safe_cut_returns_none_without_a_clear_candidate():
    clips = np.arange(0, 20_000, 100)
    assert chunks.safe_cut(clips, 10_000, 20_000, 1000, 2000) is None


def test_no_cuts_when_chunking_is_off_or_the_file_is_short():
    assert not chunks.plan_cuts(_audio(30), RATE, 0.95, 0.0)
    assert not chunks.plan_cuts(_audio(30), RATE, 0.95, 60.0)


def test_bounds_cover_the_file_without_gaps():
    assert chunks.bounds([256, 1024], 2000) == [(0, 256), (256, 1024), (1024, 2000)]
    assert chunks.bounds([], 2000) == [(0, 2000)]


def test_a_sample_at_float32_threshold_counts_as_clipped():
    audio = _audio(1)
    audio[7, 0] = np.float32(0.95)
    assert chunks.clipped_indices(audio, 0.95).tolist() == [7]


def test_no_cut_lands_within_the_guard_of_either_end():
    assert chunks.safe_cut(np.zeros(0, dtype=np.int64), 24_900, 25_000, 1000, 2000) == 23_808


def test_a_file_clipped_everywhere_has_no_cut_and_one_span():
    audio = _audio(30, clipped=range(0, 30 * RATE, 300))
    cuts = chunks.plan_cuts(audio, RATE, 0.95, 5.0)
    assert cuts == []
    assert chunks.bounds(cuts, audio.shape[0]) == [(0, audio.shape[0])]


@pytest.mark.parametrize("block", [137, 4096])
def test_dense_scan_keeps_only_guard_endpoints_and_preserves_both_plans(tmp_path, block):
    audio = _audio(30)
    audio[100:6400:2, 0] = 0.95
    audio[9456:19234, 1] = -1.0
    audio[24256:, 0] = 1.0
    source = tmp_path / "dense.wav"
    sf.write(source, audio, RATE, subtype="FLOAT")
    full = chunks.clipped_indices(audio, 0.95)
    compact, total, rate = chunks.scan_clips(source, 0.95, block)
    assert compact.size <= 2 * 30
    assert chunks.plan_cuts_from(compact, total, rate, 3) == chunks.plan_cuts_from(full, total, rate, 3)
    assert cathar_declip_confined.chunk_bounds(compact, total, rate) == cathar_declip_confined.chunk_bounds(full, total, rate)
