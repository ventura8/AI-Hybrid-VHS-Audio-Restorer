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

    with pytest.raises(FirstWrite):
        event_repair._repair_spans((stop + RATE, 2), RATE, _map(start, stop, split), (fetch, store))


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


def test_gap_past_the_band_limit_can_still_take_a_matching_copy(monkeypatch):
    monkeypatch.setattr(event_repair.cfg, "TWO_PASS_GAP_SIMILARITY", True)
    monkeypatch.setattr(event_repair_lsar, "MAX_GAP_SAMPLES", 4096)
    audio = np.random.default_rng(42).normal(0, 0.01, 24000)
    audio[12000:16800] = 0.0
    audio[3000:7800] = 0.25
    assert event_repair.fill_gap(audio, 12000, 16800, 1.0, RATE, pick=lambda _: (3000, None))
    assert np.std(audio[13000:15000]) < 1e-10
    assert audio[14000] > 0.1
