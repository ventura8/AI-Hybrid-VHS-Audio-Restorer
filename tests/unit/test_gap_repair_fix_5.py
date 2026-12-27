"""The fifth gap-repair review: an all-channel gap split by one channel's own extension takes one similarity pick for
every channel, chosen once before any part is repaired for the gap's whole outer span (its template clear of the
extension), and every part, the extension included, copies its share of that stretch."""

import numpy as np
import pytest

from modules import config as cfg
from modules import event_repair, gap_similarity

RATE = 8000
SPLIT = slice(48000, 49600)
EVENTS = [
    {"type": "dropout", "channel": None, "start": 48000, "end": 49600, "severity": 40},
    {"type": "dropout", "channel": 0, "start": 47700, "end": 48000, "severity": 40},
]


def _clean(seed):
    rng = np.random.default_rng(seed)
    t = np.arange(RATE * 12) / RATE
    tone = np.sin(2 * np.pi * 220 * t + 3 * np.sin(2 * np.pi * 5 * t)) + 0.5 * np.sin(2 * np.pi * 660 * t)
    mono = tone + 0.05 * rng.standard_normal(t.size)
    return np.stack([mono, 0.8 * mono], axis=1).astype(np.float32)


def _damaged(clean):
    damaged = clean.copy()
    damaged[SPLIT] = 0.0
    damaged[47700:48000, 0] = 0.0
    return damaged


def _repair(damaged, monkeypatch, similarity, calls=None):
    monkeypatch.setattr(cfg, "TWO_PASS_GAP_SIMILARITY", similarity)
    if calls is not None:
        original = gap_similarity.best_start

        def spy(*args, **kwargs):
            calls.append(original(*args, **kwargs))
            return calls[-1]

        monkeypatch.setattr(gap_similarity, "best_start", spy)
    return event_repair.repair_array(damaged, RATE, {"version": 2, "sample_rate": RATE, "events": EVENTS})[0]


def _error_db(repaired, clean, channel, span=SPLIT):
    reference = clean[span, channel]
    return 10.0 * np.log10(np.mean((repaired[span, channel] - reference) ** 2) / np.mean(reference**2))


@pytest.mark.parametrize("seed", range(3))
def test_the_split_gap_is_picked_once_for_every_channel(seed, monkeypatch):
    calls = []
    _repair(_damaged(_clean(seed)), monkeypatch, True, calls)
    assert len(calls) == 1
    assert calls[0] is not None


@pytest.mark.parametrize("seed", range(3))
def test_both_channels_copy_the_same_stretch(seed, monkeypatch):
    clean = _clean(seed)
    repaired = _repair(_damaged(clean), monkeypatch, True)
    inside = slice(SPLIT.start + 40, SPLIT.stop - 40)
    np.testing.assert_allclose(repaired[inside, 1], 0.8 * repaired[inside, 0], atol=1e-5)


@pytest.mark.parametrize("seed", range(3))
def test_the_copy_is_no_worse_than_the_ar_fill(seed, monkeypatch):
    clean = _clean(seed)
    on = _repair(_damaged(clean), monkeypatch, True)
    off = _repair(_damaged(clean), monkeypatch, False)
    for channel in (0, 1):
        assert _error_db(on, clean, channel) <= _error_db(off, clean, channel)
    extension = slice(47700, 48000)
    assert _error_db(on, clean, 0, extension) <= _error_db(off, clean, 0, extension)
    assert np.abs(on[extension, 0]).max() <= np.abs(clean[:, 0]).max()


def test_a_copy_reaching_past_the_block_is_refused():
    assert not event_repair._fits((10, 500, 700), 1000, RATE)
    assert not event_repair._fits((500, 100, 700), 1000, RATE)
    assert event_repair._fits((300, 500, 600), 1000, RATE)
