"""Merged dropouts keep their full extent without a gap-sized window or normal matrix."""

import numpy as np
import pytest

from modules import event_repair, event_repair_lsar, gap_synthesis

RATE = 48000
LIMIT = 262144


class FirstWrite(Exception):
    """Stop the virtual tape after the first bounded write."""


def _map(start, stop, split=False):
    events = [{"type": "dropout", "channel": None, "start": start, "end": stop, "severity": 80.0}]
    if split:
        events.append({"type": "click", "channel": 0, "start": stop, "end": stop + 10})
    return {"version": 2, "sample_rate": RATE, "events": events}


@pytest.mark.parametrize("split", [False, True])
def test_half_hour_mute_starts_writing_without_fetching_the_gap(split, monkeypatch):
    start = RATE
    stop = start + 1800 * RATE
    monkeypatch.setattr(event_repair.cfg, "TWO_PASS_GAP_SIMILARITY", True)

    def fetch(lo, hi):
        assert hi - lo <= LIMIT
        return np.random.default_rng(lo).normal(0, 0.01, (hi - lo, 2)).astype(np.float32)

    def store(first, rows):
        assert start <= first < first + len(rows) <= stop
        assert len(rows) <= LIMIT
        raise FirstWrite

    found = _map(start, stop, split)
    with pytest.raises(FirstWrite):
        event_repair._repair_spans((stop + RATE, 2), RATE, found, (fetch, store))


def test_lsar_rejects_an_oversize_system_before_allocating_the_band(monkeypatch):
    def oversized(lags, count):
        pytest.fail(f"requested a {len(lags)} by {count} band")

    monkeypatch.setattr(event_repair_lsar, "_banded", oversized)
    window = np.zeros(LIMIT + 385)
    assert not event_repair_lsar.lsar(window, 192, 193 + LIMIT, np.ones(193))


@pytest.mark.parametrize("split", [False, True])
def test_streamed_repair_fills_the_entire_gap_and_preserves_surrounding_audio(split, monkeypatch):
    start, stop = 480, 480 + LIMIT + 17
    audio = np.random.default_rng(42).normal(0, 0.01, (stop + 480, 2)).astype(np.float32)
    audio[start:stop] = 0.0
    if split:
        audio[slice(stop, stop + 10), 0] = 1.0
    monkeypatch.setattr(event_repair_lsar, "_banded", _bounded_band(event_repair_lsar._banded))
    repaired, count = event_repair.repair_array(audio, RATE, _map(start, stop, split))
    assert count == 1 + int(split)
    assert np.all(np.abs(repaired[start:stop]) > 0)
    np.testing.assert_array_equal(repaired[:start], audio[:start])
    tail = slice(stop + 10, None)
    np.testing.assert_array_equal(repaired[tail], audio[tail])
    np.testing.assert_array_equal(repaired[stop:, 1], audio[stop:, 1])


def _bounded_band(original):
    def checked(lags, count):
        assert count <= LIMIT
        return original(lags, count)

    return checked


@pytest.mark.parametrize("leading", [False, True])
def test_one_sided_stream_is_independent_of_block_size(leading, monkeypatch):
    monkeypatch.setattr(event_repair_lsar, "MAX_GAP_SAMPLES", 4096)
    start = 0 if leading else 480
    stop = start + 4800
    audio = np.random.default_rng(42).normal(0, 0.01, 5280)
    audio[start:stop] = 0.0
    other = audio.copy()
    assert event_repair.fill_gap(audio, start, stop, 1.0, RATE)
    monkeypatch.setattr(gap_synthesis, "BLOCK_SAMPLES", 257)
    assert event_repair.repair_one(other[:, None], _map(start, stop)["events"][0], (start, stop), RATE) == 1
    np.testing.assert_array_equal(other, audio)
    assert np.std(other[start:stop]) > 0.001


def test_no_clean_edge_leaves_the_gap_alone():
    audio = np.zeros((LIMIT + 1, 2), dtype=np.float32)
    repaired, count = event_repair.repair_array(audio, RATE, _map(0, len(audio)))
    assert count == 0
    np.testing.assert_array_equal(repaired, audio)


@pytest.mark.parametrize("leading", [False, True])
@pytest.mark.parametrize("length", [4096, LIMIT + 1])
def test_gap_finds_clean_history_beyond_a_pending_clip(leading, length, monkeypatch):
    monkeypatch.setattr(event_repair.cfg, "TWO_PASS_GAP_SIMILARITY", False)
    history = 4096
    start = 0 if leading else 480 + history
    gap = slice(start, start + length)
    clip = slice(gap.stop, gap.stop + history) if leading else slice(480, gap.start)
    audio = np.random.default_rng(42).normal(0, 0.01, (480 + history + length, 2)).astype(np.float32)
    audio[gap] = 0.0
    audio[clip, 0] = 1.0
    defects = _map(gap.start, gap.stop)
    defects["events"].append({"type": "clip", "channel": 0, "start": clip.start, "end": clip.stop, "severity": 1.0})
    repaired, _ = event_repair.repair_array(audio, RATE, defects)
    assert np.all(np.std(repaired[gap], axis=0) > 0.001)
    np.testing.assert_array_equal(repaired[clip, 1], audio[clip, 1])
    audio[clip, 0] = -1.0
    other, _ = event_repair.repair_array(audio, RATE, defects)
    np.testing.assert_array_equal(repaired[gap], other[gap])


@pytest.mark.parametrize("leading", [True, False])
@pytest.mark.parametrize("channel", [0, 1])
def test_four_clean_samples_at_window_boundary_do_not_hide_programme(leading, channel, monkeypatch):
    monkeypatch.setattr(event_repair.cfg, "TWO_PASS_GAP_SIMILARITY", False)
    audio = np.random.default_rng(42).normal(0, 0.01, (8192 + 480, 2)).astype(np.float32)
    audio[:4096] = 0.0
    audio[8188:8192, channel] = [0.0, 0.0, 0.0, 0.125]
    gap, clip = slice(0, 4096), slice(4096, 8188)
    if not leading:
        audio = audio[::-1]
        gap, clip = slice(4576, 8672), slice(484, 4576)
    defects = _map(gap.start, gap.stop)
    defects["events"].append({"type": "clip", "channel": channel, "start": clip.start, "end": clip.stop, "severity": 1.0})
    audio[clip, channel] = 1.0
    repaired, _ = event_repair.repair_array(audio, RATE, defects)
    audio[clip, channel] = -1.0
    other, _ = event_repair.repair_array(audio, RATE, defects)
    assert np.all(np.std(repaired[gap], axis=0) > 0.001)
    np.testing.assert_array_equal(repaired[gap], other[gap])
    np.testing.assert_array_equal(repaired[clip, 1 - channel], audio[clip, 1 - channel])


def test_short_gap_reads_past_several_masked_blocks_without_widening_its_window(monkeypatch):
    monkeypatch.setattr(event_repair.cfg, "TWO_PASS_GAP_SIMILARITY", False)
    block = gap_synthesis.HISTORY_SAMPLES
    stop = 64
    clean = stop + 9 * block - 2
    defects = _map(0, stop)
    defects["events"].append({"type": "clip", "channel": 0, "start": stop, "end": clean})
    reads = []

    def fetch(lo, hi):
        reads.append((lo, hi))
        assert hi - lo <= block + stop
        return np.random.default_rng(lo).normal(0, 0.01, (hi - lo, 1)).astype(np.float32)

    def store(first, rows):
        assert (first, len(rows)) == (0, stop)
        assert np.std(rows) > 0.001
        raise FirstWrite

    with pytest.raises(FirstWrite):
        event_repair._repair_spans((clean + 480, 1), RATE, defects, (fetch, store))
    assert reads == [(0, stop + block), (clean, clean + 480)]


@pytest.mark.parametrize("leading", [False, True])
def test_stream_joins_history_across_mask_blocks_and_advances_in_bounded_steps(leading, monkeypatch):
    skip = 9 * gap_synthesis.HISTORY_SAMPLES - 2
    clean = np.random.default_rng(42).normal(0, 0.01, 480)
    audio = np.concatenate((np.zeros(64), np.ones(skip), clean))[:, None]
    damaged = audio[:, 0] == 1
    span = (0, 64)
    if not leading:
        audio, damaged = audio[::-1], damaged[::-1]
        span = (len(audio) - 64, len(audio))
    calls = []
    original = gap_synthesis.scipy.signal.lfilter

    def filtered(b, a, samples, **kwargs):
        calls.append(len(samples))
        return original(b, a, samples, **kwargs)

    def pending(bounds, _channel):
        assert bounds[1] - bounds[0] <= gap_synthesis.HISTORY_SAMPLES
        return damaged[slice(*bounds)]

    def fetch(lo, hi):
        assert hi - lo <= gap_synthesis.HISTORY_SAMPLES
        return audio[lo:hi]

    monkeypatch.setattr(gap_synthesis.scipy.signal, "lfilter", filtered)
    access = fetch, event_repair._array_access(audio)[1]
    assert gap_synthesis.stream(span, 192, [0], len(audio), access, pending) == 1
    assert calls == [480, gap_synthesis.BLOCK_SAMPLES, skip - gap_synthesis.BLOCK_SAMPLES, 64, 64]
    assert np.std(audio[slice(*span)]) > 0.001


def test_gap_past_the_band_limit_can_still_take_a_matching_copy(monkeypatch):
    monkeypatch.setattr(event_repair.cfg, "TWO_PASS_GAP_SIMILARITY", True)
    monkeypatch.setattr(event_repair_lsar, "MAX_GAP_SAMPLES", 4096)
    audio = np.random.default_rng(42).normal(0, 0.01, 24000)
    audio[12000:16800] = 0.0
    audio[3000:7800] = 0.25
    assert event_repair.fill_gap(audio, 12000, 16800, 1.0, RATE, pick=lambda _: (3000, None))
    assert np.std(audio[13000:15000]) < 1e-10
    assert audio[14000] > 0.1
