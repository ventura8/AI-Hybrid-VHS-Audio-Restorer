"""The open plateau run carried across read blocks holds its state, not its samples (`declip_threshold._Polarity`)."""

import tracemalloc

import numpy as np
import pytest
import soundfile as sf

from modules import declip_threshold

RATE = 48000
BOUND = 40e6


def _constant_peak_memory(seconds):
    """tracemalloc's peak while one polarity held at 0.06 for `seconds` is searched in `BLOCK` reads."""
    searcher = declip_threshold._Polarity(1.0, 0.06)
    total, done = seconds * RATE, 0
    tracemalloc.start()
    while done < total:
        count = min(declip_threshold.BLOCK, total - done)
        searcher.feed(np.full(count, 0.06, dtype=np.float32))
        done += count
    searcher.feed(np.zeros(0, dtype=np.float32), True)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak, searcher.levels


@pytest.mark.parametrize("seconds", [60, 240])
def test_a_channel_held_at_one_value_stays_in_a_fixed_memory_bound(seconds):
    peak, levels = _constant_peak_memory(seconds)
    assert peak < BOUND
    assert not levels


def _tone(seconds=3.0):
    t = np.arange(int(seconds * RATE)) / RATE
    return 0.6 * np.sin(2 * np.pi * 220 * t)


def _clipped(level):
    return np.clip(_tone(), -level, level)


def _spanning_run():
    """A clip at 0.4 held for 2,500 samples from sample 900: across three 1,000-sample blocks, then clipped crests."""
    data = _clipped(0.4)
    data[:3600] = 0.0
    data[900:3400] = 0.4
    return data


FIXTURES = {
    "clipped": lambda: _clipped(0.4),
    "open_tail": lambda: np.concatenate([_clipped(0.4), np.full(10, 0.4)]),
    "spanning": _spanning_run,
    "held_start": lambda: np.concatenate([np.full(5000, 0.4), _clipped(0.4)]),
}


def _levels(tmp_path, name, block):
    path = tmp_path / f"{name}.wav"
    sf.write(str(path), FIXTURES[name](), RATE, subtype="FLOAT")
    return declip_threshold.measured_plateaus(path, block)


@pytest.mark.parametrize("name", sorted(FIXTURES))
@pytest.mark.parametrize("block", [37, 1000, 4096, 1 << 20])
def test_run_counts_and_levels_do_not_depend_on_the_block(tmp_path, name, block):
    assert _levels(tmp_path, name, block) == _levels(tmp_path, name, 1 << 24)


def test_the_run_spanning_three_blocks_is_one_plateau(tmp_path):
    whole = _levels(tmp_path, "spanning", 1 << 24)[0][0][1]
    split = _levels(tmp_path, "spanning", 1000)[0][0][1]
    assert split == whole
    assert pytest.approx(0.4) in split


def test_a_run_that_breaks_on_the_next_blocks_first_sample_keeps_its_step():
    searcher = declip_threshold._Polarity(1.0, 0.5)
    searcher.feed(np.array([0.1, 0.5, 0.5, 0.5]))
    searcher.feed(np.array([0.2, 0.1]), True)
    assert searcher.levels == [0.5]
