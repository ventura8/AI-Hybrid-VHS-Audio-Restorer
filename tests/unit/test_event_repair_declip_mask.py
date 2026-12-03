"""declip's fits leave the other clipped samples out; interpolate without an exclusion keeps its bytes."""

import numpy as np

from modules import event_repair, impulse_repair

RATE = 48000


def _clean():
    """Two partials and a faint floor, one second."""
    t = np.arange(RATE) / RATE
    rng = np.random.default_rng(2)
    return 0.4 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 1210 * t) + 0.002 * rng.standard_normal(RATE)


def test_declip_keeps_the_other_clipped_runs_out_of_each_fit(monkeypatch):
    """No AR fit reads a clipped run not yet repaired: the first fit sees no flat top; later ones may read the runs
    already repaired (held past the level), which are no longer damage (2026-12-03)."""
    clipped = np.clip(_clean() * 3.0, -0.9, 0.9)
    span = (20000, 22000)
    fitted = []
    real = event_repair._coefficients

    def record(samples, order):
        fitted.append(float(np.max(np.abs(samples))))
        return real(samples, order)

    monkeypatch.setattr(event_repair, "_coefficients", record)
    window = clipped[slice(span[0] - 4096, span[1] + 4096)].astype(np.float64)
    runs = impulse_repair._spans(np.abs(window[4096:-4096]) >= 0.9 * event_repair.CLIP_LEVEL_SHARE)
    assert len(runs) > 1
    assert event_repair.declip(window, 4096, 4096 + span[1] - span[0], 0.5, RATE)
    assert len(fitted) == len(runs)
    assert fitted[0] < 0.9 * event_repair.CLIP_LEVEL_SHARE


def test_interpolate_without_an_exclusion_keeps_the_gap_only_fit():
    """With nothing excluded the first fit is the samples either side of the gap, as before (bytes unchanged)."""
    window = _clean()[:8000].astype(np.float64)
    reference = window.copy()
    coefficients = event_repair._coefficients(np.concatenate([reference[:4000], reference[4010:]]), 48)
    assert event_repair.lsar(reference, 4000, 4010, coefficients)
    for _ in range(event_repair.JANSSEN_ITERATIONS - 1):
        event_repair.lsar(reference, 4000, 4010, impulse_repair._ar_coefficients(reference, 48))
    assert event_repair.interpolate(window, 4000, 4010, 48)
    assert np.array_equal(window, reference)
