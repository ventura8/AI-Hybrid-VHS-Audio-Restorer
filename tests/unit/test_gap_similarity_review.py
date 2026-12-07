"""`two_pass_gap_similarity` review fixes: a non-finite score never passes the threshold, a stereo dropout copies the
same stretch into every channel, and a copy never takes another event's unrepaired span."""

from unittest.mock import patch

import numpy as np

from modules import config as cfg
from modules import event_repair, gap_similarity

RATE = 48000
NOTES_HZ = (224.0, 336.0, 280.0, 416.0)
GAP = (int(1.6 * RATE) - 3600, int(1.6 * RATE) + 3600)


def _melody(seconds=3.0, seed=5):
    rng = np.random.default_rng(seed)
    t = np.arange(int(RATE * seconds)) / RATE
    freq = np.asarray(NOTES_HZ)[(t // 0.125).astype(int) % len(NOTES_HZ)]
    phase = 2.0 * np.pi * np.cumsum(freq) / RATE
    return 0.3 * np.sin(phase) + 0.1 * np.sin(2.0 * phase) + 0.003 * rng.standard_normal(len(t))


def _event(span, kind="dropout"):
    return {"type": kind, "start": span[0], "end": span[1], "channel": None, "severity": 0.5, "meta": {}}


def _map(*events):
    return {"version": 1, "sample_rate": RATE, "source_sha": "0" * 64, "events": list(events)}


def test_a_nan_in_the_context_copies_nothing():
    """One NaN makes every score NaN; the copy is refused, not candidate 0 taken unchecked."""
    window = _melody()
    window[slice(GAP[0], GAP[1])] = 0.0
    window[100] = np.nan
    held = window.copy()
    assert not gap_similarity.fill(window, *GAP, RATE)
    assert np.array_equal(window, held, equal_nan=True)


def test_non_finite_scores_are_dropped():
    """Only finite scores reach the pick."""
    window = _melody()
    window[100] = np.nan
    _, score = gap_similarity.scores(window, *GAP, 1440)
    assert np.all(np.isfinite(score))


def test_a_stereo_dropout_copies_one_stretch_into_both_channels():
    """An event over every channel copies the same offset into each, keeping the stereo image."""
    rng = np.random.default_rng(0)
    base = _melody()
    stereo = np.stack([base + 0.05 * rng.standard_normal(len(base)) for _ in range(2)], axis=1).astype(np.float32)
    stereo[slice(GAP[0], GAP[1])] = 0.0
    picks = []
    real = gap_similarity.copy_from

    def spy(window, start, stop, rate, best):
        picks.append(best)
        return real(window, start, stop, rate, best)

    with patch.object(cfg, "TWO_PASS_GAP_SIMILARITY", True), patch.object(gap_similarity, "copy_from", spy):
        event_repair.repair_array(stereo, RATE, _map(_event(GAP)))
    assert len(picks) == 2 and picks[0] is not None and picks[0] == picks[1]


def test_a_copy_never_takes_another_event_s_span():
    """A burst the map marks as an event, sitting on the best match, is never copied into the gap."""
    clean = _melody()
    best = gap_similarity.best_start(clean.copy(), *GAP, RATE)
    damaged = clean.copy()
    damaged[slice(GAP[0], GAP[1])] = 0.0
    burst = (best, best + GAP[1] - GAP[0])
    damaged[slice(burst[0], burst[1])] = 5.0
    with (
        patch.object(cfg, "TWO_PASS_GAP_SIMILARITY", True),
        patch.object(event_repair, "REPAIRS", dict(event_repair.REPAIRS, clip=lambda *a, **k: False)),
    ):
        out = event_repair.repair_array(damaged[:, None].astype(np.float32), RATE, _map(_event(GAP), _event(burst, "clip")))[0][:, 0]
    assert float(np.max(np.abs(out[slice(GAP[0], GAP[1])]))) < 1.0
