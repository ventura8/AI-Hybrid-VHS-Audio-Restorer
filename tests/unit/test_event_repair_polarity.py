"""Event declip per polarity: each side read at its own ceiling, runs closer than the AR order solved together."""

import numpy as np
import pytest

from modules import event_repair, event_repair_lsar, impulse_repair

RATE = 48000


def _event(kind, span, channel=None, severity=0.5):
    return {"type": kind, "start": span[0], "end": span[1], "channel": channel, "severity": severity, "meta": {}}


def _map(*events, rate=RATE):
    return {"version": 1, "sample_rate": rate, "source_sha": "0" * 64, "events": list(events)}


def _clean(seconds=2.0, seed=3):
    rng = np.random.default_rng(seed)
    t = np.arange(int(RATE * seconds)) / RATE
    return 0.3 * np.sin(2 * np.pi * 220 * t) + 0.12 * np.sin(2 * np.pi * 1330 * t + 0.4) + 0.01 * rng.standard_normal(len(t))


def _error_db(estimate, clean, span):
    lo, hi = span
    return 10.0 * np.log10(float(np.sum((estimate[lo:hi] - clean[lo:hi]) ** 2)) + 1e-20)


def _asymmetric_clip(seconds=0.5):
    """A 440 Hz tone (a crest every 109 samples, the opposite one about 55 later) swelling over samples 8000-8400 and
    clipped there at +0.22 and -0.26."""
    t = np.arange(int(RATE * seconds)) / RATE
    swell = 0.15 + 0.15 * np.exp(-(((np.arange(len(t)) - 8200) / 160.0) ** 2))
    clean = swell * np.sin(2 * np.pi * 440 * t) + 0.02 * np.sin(2 * np.pi * 1700 * t + 0.3)
    return clean, np.clip(clean, -0.26, 0.22)


def _assert_runs_cluster_closer_than_the_order(clipped, span):
    runs = impulse_repair._spans(event_repair.at_ceiling(clipped[slice(*span)], (0.22, 0.26)))
    gaps = [b[0] - a[1] for a, b in zip(runs, runs[1:])]
    assert min(gaps) < 60
    assert len(runs) >= 4
    assert all(len(cluster) > 1 for cluster in event_repair._clusters(runs, event_repair.ar_order(1.0)))


def _assert_each_polarity_held_at_its_ceiling(out, source):
    for sign, level in ((1.0, 0.22), (-1.0, 0.26)):
        was = sign * source >= level * event_repair.CLIP_LEVEL_SHARE
        assert was.any()
        assert np.all(sign * out[was] >= level - 1e-6)


def test_declip_reads_each_polarity_at_its_own_ceiling_and_joins_runs_closer_than_the_order():
    clean, clipped = _asymmetric_clip()
    span = (8000, 8400)
    assert event_repair.clip_levels(clipped[slice(*span)]) == pytest.approx((0.22, 0.26))
    _assert_runs_cluster_closer_than_the_order(clipped, span)
    repaired, count = event_repair.repair_array(clipped[:, None], RATE, _map(_event("clip", span, severity=6.0)))
    out = repaired[slice(*span), 0].astype(np.float64)
    _assert_each_polarity_held_at_its_ceiling(out, clipped[slice(*span)])
    assert np.array_equal(repaired[: span[0], 0], clipped[: span[0]].astype(repaired.dtype))
    assert count == 1
    assert _error_db(repaired[:, 0].astype(np.float64), clean, span) < _error_db(clipped, clean, span) - 6.0


def test_masked_lsar_matches_the_contiguous_solver_on_one_run():
    window = _clean(0.1)[:3000].copy()
    other = window.copy()
    coefficients = impulse_repair._ar_coefficients(window, 32)
    assert event_repair.lsar(window, 1000, 1040, coefficients)
    assert event_repair_lsar.masked_lsar(other, np.arange(1000, 1040), coefficients)
    assert np.allclose(window, other, atol=1e-6)
    assert not event_repair_lsar.masked_lsar(other, np.arange(5, 10), coefficients)


def test_a_one_sided_clip_marks_only_that_side():
    assert event_repair.at_ceiling(np.array([0.5, -0.1, 0.0]), (0.5, 0.0)).tolist() == [True, False, False]
