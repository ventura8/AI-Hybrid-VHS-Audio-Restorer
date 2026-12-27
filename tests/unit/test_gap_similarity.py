"""`two_pass_gap_similarity`: a gap past 80 ms filled from the best-matching stretch of the same recording.

What these pin: the key is off and, off, the event repair never calls the copy; on, a long dropout over programme
that changes inside the gap comes out far closer to the clean signal than the AR fill leaves it; only the gap's
samples change; a recording with nothing alike keeps the AR fill; and no candidate overlaps the gap.
"""

from unittest.mock import patch

import numpy as np

from modules import config as cfg
from modules import event_repair, gap_similarity

RATE = 48000
NOTE_S = 0.125
# Whole cycles per note (28, 42, 35 and 52), so the melody repeats exactly every 0.5 s.
NOTES_HZ = (224.0, 336.0, 280.0, 416.0)
GAP = (int(1.6 * RATE) - 3600, int(1.6 * RATE) + 3600)


def _melody(seconds=3.0, seed=5):
    """Four 125 ms notes repeating every 0.5 s, each with two partials, over a faint noise floor."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(RATE * seconds)) / RATE
    note = (t // NOTE_S).astype(int) % len(NOTES_HZ)
    freq = np.asarray(NOTES_HZ)[note]
    phase = 2.0 * np.pi * np.cumsum(freq) / RATE
    return 0.3 * np.sin(phase) + 0.1 * np.sin(2.0 * phase) + 0.003 * rng.standard_normal(len(t))


def _map(span):
    event = {"type": "dropout", "start": span[0], "end": span[1], "channel": None, "severity": 0.5, "meta": {}}
    return {"version": 1, "sample_rate": RATE, "source_sha": "0" * 64, "events": [event]}


def _dropped(clean, span=GAP):
    damaged = clean.copy()
    damaged[slice(*span)] = 0.0
    return damaged[:, None].astype(np.float32)


def _error_db(estimate, clean, span=GAP):
    lo, hi = span
    return 10.0 * np.log10(float(np.sum((estimate[lo:hi] - clean[lo:hi]) ** 2)) + 1e-20)


def _repaired(damaged, on):
    with patch.object(cfg, "TWO_PASS_GAP_SIMILARITY", on):
        return event_repair.repair_array(damaged, RATE, _map(GAP))[0][:, 0]


def test_the_key_defaults_to_off():
    """Every output keeps its bytes until the AI ear confirms the copy."""
    assert cfg.CONFIG["two_pass_gap_similarity"] is False
    assert cfg.TWO_PASS_GAP_SIMILARITY is False


def test_off_the_repair_never_reaches_the_copy():
    """Off, a long dropout keeps the AR fill alone."""
    damaged = _dropped(_melody())
    with (
        patch.object(gap_similarity, "best_start", side_effect=AssertionError("searched while disabled")),
        patch.object(gap_similarity, "copy_from", side_effect=AssertionError("copied while disabled")),
    ):
        off = _repaired(damaged, False)
    assert np.all(np.isfinite(off))


def test_off_the_context_is_the_ar_fill_s_own():
    """Off, the context is the AR fill's; on, the copy reads 4 s either side."""
    event = _map(GAP)["events"][0]
    with patch.object(cfg, "TWO_PASS_GAP_SIMILARITY", False):
        assert event_repair.context_margin(event, *GAP, RATE) == max(event_repair.CONTEXT_MIN_SAMPLES, GAP[1] - GAP[0])
    with patch.object(cfg, "TWO_PASS_GAP_SIMILARITY", True):
        assert event_repair.context_margin(event, *GAP, RATE) == int(gap_similarity.SIMILARITY_CONTEXT_S * RATE)


def test_a_short_gap_never_takes_the_copy():
    """A gap of 80 ms or less keeps Burg Janssen alone."""
    with patch.object(cfg, "TWO_PASS_GAP_SIMILARITY", True):
        assert not event_repair.long_gap(int(0.08 * RATE), RATE)
        assert event_repair.long_gap(int(0.08 * RATE) + 1, RATE)


def test_on_a_long_gap_over_changing_programme_comes_out_far_closer():
    """A 150 ms dropout across a note change: the copy lands near the floor."""
    clean = _melody()
    damaged = _dropped(clean)
    off, on = _repaired(damaged, False), _repaired(damaged, True)
    assert _error_db(on, clean) < _error_db(off, clean) - 10.0
    assert _error_db(on, clean) < 10.0 * np.log10(float(np.sum(clean[slice(*GAP)] ** 2))) - 15.0


def test_on_only_the_gap_s_samples_change():
    """Every sample outside the gap keeps its value."""
    damaged = _dropped(_melody())
    on = _repaired(damaged, True)
    keep = np.ones(len(on), dtype=bool)
    keep[slice(*GAP)] = False
    assert np.array_equal(on[keep], damaged[keep, 0])


def test_nothing_alike_keeps_the_ar_fill():
    """White noise has no stretch alike: nothing is copied."""
    rng = np.random.default_rng(1)
    window = rng.standard_normal(RATE)
    window[20000:26000] = 0.0
    held = window.copy()
    assert not gap_similarity.fill(window, 20000, 26000, RATE)
    assert np.array_equal(window, held)


def test_no_candidate_touches_the_gap_or_its_neighbourhoods():
    """A candidate and its neighbourhoods lie clear of the gap's."""
    neighbour = 100
    starts, score = gap_similarity.scores(np.sin(np.arange(20000) * 0.01), 9000, 11000, neighbour)
    assert len(starts) == len(score) > 0
    body_end = starts + 2000 + neighbour
    assert np.all((body_end <= 9000 - neighbour) | (starts - neighbour >= 11000 + neighbour))


def test_a_window_too_short_for_the_template_scores_nothing():
    """No room for the template, or for a candidate, scores nothing."""
    starts, score = gap_similarity.scores(np.ones(500), 10, 400, 50)
    assert starts.size == 0
    assert score.size == 0
    starts, score = gap_similarity.scores(np.ones(3000), 1000, 2000, 100)
    assert starts.size == 0
    assert score.size == 0


def test_the_crossfade_rises_from_the_edges_and_holds_one_inside():
    """The copy's weight starts near 0 at either edge and holds 1 inside."""
    weight = gap_similarity.crossfade(100, 10)
    assert weight[0] < 0.05
    assert weight[-1] < 0.05
    assert np.all(weight[10:90] == 1.0)
    assert np.array_equal(gap_similarity.crossfade(5, 0), np.ones(5))
