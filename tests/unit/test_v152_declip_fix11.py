"""Review fix 11: a NaN or infinite sample breaks the run it falls in, so the rest of the signal keeps its plateau
verdict, and finite input reads as before."""

import numpy as np
import pytest

from modules import declip_threshold


def _clipped(rate=48000, freq=1000):
    n = np.arange(rate // 4)
    return np.clip(1.2 * np.sin(2 * np.pi * freq * n / rate), -0.9, 0.9).astype(np.float32)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_sample_keeps_clip_verdict(bad):
    signal = _clipped()
    signal[1000] = bad
    assert declip_threshold.plateau_clipped(signal, 48000)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_summary_peak_stays_finite(bad):
    signal = _clipped().astype(np.float64)
    signal[1000] = bad
    peak, runs, candidates = declip_threshold.polarity_summary(signal, 48000)
    assert np.isfinite(peak) and peak == pytest.approx(0.9)
    assert runs and candidates
    assert declip_threshold.polarity_levels(signal, 48000)


def test_all_non_finite_reads_unclipped():
    assert not declip_threshold.plateau_clipped(np.full(4800, np.nan), 48000)


def test_finite_values_pass_through_unchanged():
    values = _clipped().astype(np.float64)
    assert declip_threshold._finite(values) is values
