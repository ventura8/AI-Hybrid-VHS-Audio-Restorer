"""Channel boundaries, timing and signal evidence for the experimental repairs."""

import numpy as np
import pytest
import soundfile as sf

from modules import defect_span_apply, headswitch_buzz, hum_subtract, wow_correct
from modules.defect_span_apply import Span


@pytest.mark.parametrize("right", [None, 0.25])
def test_blocked_repairs_keep_the_other_channels_changes(tmp_path, right):
    """A second 120 s event starts 22 samples later, with or without a right-channel estimate."""
    source, target = tmp_path / "in.wav", tmp_path / "out.wav"
    sf.write(source, np.ones((12022, 2)), 100, subtype="FLOAT")
    spans = [Span(0, 12000, (0,)), Span(22, 12022, (1,))]

    def estimate(_signal, start, end, _rate, span):
        level = (0.5, right)[span.channels[0]]
        return None if level is None else np.full(end - start, level)

    defect_span_apply.patch(source, target, spans, estimate, 0)
    samples, _ = sf.read(target)
    np.testing.assert_array_equal(samples[50:11950, 0], 0.5)
    np.testing.assert_array_equal(samples[50:11950, 1], 1.0 - (right or 0.0))


def test_refinement_must_still_find_the_fundamental(monkeypatch):
    """Refining to 49.5 Hz loses bin 39 while the second through fourth harmonics still stand."""
    freqs = np.fft.rfftfreq(32768, 1 / 44100)
    psd = np.full(freqs.size, 1e-8)
    psd[[39, 73, 110, 147]] = 1.0
    monkeypatch.setattr(hum_subtract, "spectrum", lambda *_args: (freqs, psd))
    assert len(hum_subtract.gate(freqs, psd, 50.0, 44100)) == 4
    assert hum_subtract.plan(np.zeros(32768), 44100, 50.0) is None


@pytest.mark.parametrize("rate, factor", [(44100, 29), (44100, 44), (48000, 48)])
def test_decimation_keeps_one_sample_grid_across_chunks(monkeypatch, rate, factor):
    """Chunking must match a single continuous transform at both whine and hum rates."""
    signal = np.random.default_rng(42).standard_normal(20123)
    reference = wow_correct.to_baseband(signal, rate, 150.0, factor)
    monkeypatch.setattr(wow_correct, "DECIMATE_CHUNK", 4096)
    actual = wow_correct.to_baseband(signal, rate, 150.0, factor)
    np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-12)


def test_neither_heads_glitch_counts_as_programme():
    """Five full-scale samples per head should leave a silent frame eligible for learning."""
    signal = np.zeros(48000 * 3)
    instants = np.arange(100, len(signal), 960)
    signal[instants[:, None] + np.arange(5)] = 1.0
    assert headswitch_buzz.subtract_template(signal, instants, 48000, 960)
    assert not signal.any()


def test_last_short_hop_reads_the_same_drift_as_the_others(monkeypatch):
    """A constant 0.5 Hz offset turns a third as far on the final 1200-sample hop."""
    rate = 48000
    signal = np.zeros(12000)
    starts = hum_subtract.frame_starts(len(signal), 7200, 3600)
    coefficients = np.exp(2j * np.pi * 0.5 * starts[:, None] / rate)
    phases = []
    monkeypatch.setattr(hum_subtract, "TRACK_PASSES", 1)
    monkeypatch.setattr(hum_subtract, "fit_frames", lambda *_args: coefficients)
    monkeypatch.setattr(hum_subtract, "steady", lambda values: values)
    monkeypatch.setattr(hum_subtract, "quiet_caps", lambda *_args: np.zeros(1))
    monkeypatch.setattr(hum_subtract, "tracked_phase", lambda _hz, offsets, *_args: phases.append(offsets))
    hum_subtract.fit_hum(signal, rate, 50.0, np.array([1.0]))
    np.testing.assert_allclose(phases[-1], 0.5)
