"""Long crackle spans: their context capped and their repair run in blocks, so memory stays bounded."""

import numpy as np

from modules import event_repair

RATE = 8000


def test_crackle_context_is_capped_and_other_kinds_keep_theirs():
    """A crackle span reads at most 0.5 s either side; a click or dropout still reads its own length."""
    assert event_repair.context_margin({"type": "crackle"}, 0, 10 * 44100, 44100) == 22050
    assert event_repair.context_margin({"type": "crackle"}, 0, 100, RATE) == event_repair.CONTEXT_MIN_SAMPLES
    assert event_repair.context_margin({"type": "dropout"}, 0, 10 * RATE, RATE) == 10 * RATE
    assert event_repair.context_margin({"type": "crackle"}, 0, 9000, 44100) == 9000


def test_long_crackle_is_cut_in_blocks():
    """A crackle span past 60 s is repaired in 60 s blocks; a shorter one or another kind whole."""
    block = int(event_repair.CRACKLE_BLOCK_S * RATE)
    assert event_repair.pieces({"type": "crackle"}, 0, 2 * block + 5, RATE) == [(0, block), (block, 2 * block), (2 * block, 2 * block + 5)]
    assert event_repair.pieces({"type": "crackle"}, 10, block + 10, RATE) == [(10, block + 10)]
    assert event_repair.pieces({"type": "dropout"}, 0, 3 * block, RATE) == [(0, 3 * block)]


def test_long_crackle_reads_bounded_windows_and_writes_only_its_span():
    """A 150 s crackle span fetches windows of a block plus 0.5 s either side and leaves the outside untouched."""
    rng = np.random.default_rng(5)
    frames = 160 * RATE
    audio = (0.05 * rng.standard_normal((frames, 1))).astype(np.float32)
    clicks = rng.integers(2 * RATE, 152 * RATE, 300)
    audio[clicks, 0] += 0.8
    out = audio.copy()
    fetched = []

    def fetch(lo, hi):
        fetched.append(hi - lo)
        return out[lo:hi]

    def store(first, rows):
        out[slice(first, first + len(rows))] = rows

    event = {"type": "crackle", "start": 2 * RATE, "end": 152 * RATE, "channel": None, "severity": 0.5, "meta": {}}
    defect_map = {"version": 2, "sample_rate": RATE, "events": [event]}
    assert (
        event_repair._repair_spans((frames, 1), RATE, defect_map, (fetch, store)),
        (max(fetched) <= int(event_repair.CRACKLE_BLOCK_S * RATE) + 2 * event_repair.CONTEXT_MIN_SAMPLES),
    ) == (1, True)
    head, tail = slice(0, 2 * RATE), slice(152 * RATE, frames)
    assert np.array_equal(out[head], audio[head])
    assert np.array_equal(out[tail], audio[tail])
    assert np.abs(out[clicks, 0]).mean() < np.abs(audio[clicks, 0]).mean()
