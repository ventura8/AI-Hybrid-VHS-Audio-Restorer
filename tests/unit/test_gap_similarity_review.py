"""`two_pass_gap_similarity` review fixes: a non-finite score never passes the threshold, a stereo dropout copies the
same stretch into every channel, and a copy never takes another event's unrepaired span."""

from unittest.mock import patch

import numpy as np
import scipy.signal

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


def _source_of(repaired, original, gap):
    """Where the copy in `repaired[gap]` came from: the start in `original` whose stretch best matches the gap's interior
    (the crossfades left out), read by normalised correlation; the noise makes the match unique."""
    pad = int(0.01 * RATE)
    interior = repaired[slice(gap[0] + pad, gap[1] - pad)].astype(np.float64)
    source = np.asarray(original, dtype=np.float64)
    corr = scipy.signal.correlate(source, interior, mode="valid", method="fft")
    energy = np.concatenate(([0.0], np.cumsum(source * source)))
    norm = np.sqrt(np.maximum(energy[slice(len(interior), None)] - energy[slice(None, -len(interior))], 1e-12))
    return int(np.argmax(corr / norm)) - pad


def test_a_stereo_dropout_copies_one_stretch_into_both_channels():
    """A 200 ms dropout over both channels of a 220 Hz programme with independent noise copies the same source offset
    into each channel, keeping the stereo image."""
    rng = np.random.default_rng(0)
    t = np.arange(int(RATE * 3.0)) / RATE
    tone = 0.8 * np.sin(2.0 * np.pi * 220.0 * t)
    stereo = np.stack([tone + 0.3 * rng.standard_normal(len(t)) for _ in range(2)], axis=1).astype(np.float32)
    gap = (int(1.5 * RATE) - int(0.1 * RATE), int(1.5 * RATE) + int(0.1 * RATE))
    original = stereo.copy()
    stereo[slice(*gap)] = 0.0
    with patch.object(cfg, "TWO_PASS_GAP_SIMILARITY", True):
        out = event_repair.repair_array(stereo, RATE, _map(_event(gap)))[0]
    left, right = (_source_of(out[:, channel], original[:, channel], gap) for channel in range(2))
    assert abs(left - gap[0]) >= gap[1] - gap[0]
    assert left == right


def test_a_copy_never_takes_another_event_s_span():
    """A click the map marks as another event, inside the stretch that would otherwise be copied, never reaches the gap."""
    clean = _melody()
    probe = clean.copy()
    probe[slice(*GAP)] = 0.0
    assert gap_similarity.fill(probe, *GAP, RATE)
    best = _source_of(probe, clean, GAP)
    middle = best + (GAP[1] - GAP[0]) // 2
    click = (middle - 24, middle + 24)
    damaged = clean.copy()
    damaged[slice(*GAP)] = 0.0
    damaged[slice(*click)] = 5.0
    with (
        patch.object(cfg, "TWO_PASS_GAP_SIMILARITY", True),
        patch.object(event_repair, "REPAIRS", dict(event_repair.REPAIRS, clip=lambda *a, **k: False)),
    ):
        out = event_repair.repair_array(damaged[:, None].astype(np.float32), RATE, _map(_event(GAP), _event(click, "clip")))[0][:, 0]
    assert float(np.max(np.abs(out[slice(*GAP)]))) < 1.0


def _mono_repair(damaged, key=True):
    """The mono repair of a lone dropout at `GAP` with the similarity copy on (or off: the AR fill alone)."""
    with patch.object(cfg, "TWO_PASS_GAP_SIMILARITY", key):
        return event_repair.repair_array(np.asarray(damaged)[:, None].astype(np.float32), RATE, _map(_event(GAP)))[0][:, 0]


def _mono_ar(damaged):
    return _mono_repair(damaged, key=False)


def test_a_dropout_inside_a_hum_span_still_takes_a_copy():
    """A hum span is no damage to copy from: a long dropout inside one still takes the best-matching stretch."""
    clean = _melody()
    damaged = clean.copy()
    damaged[slice(*GAP)] = 0.0
    hum = _event((0, len(clean)), "hum")
    with patch.object(cfg, "TWO_PASS_GAP_SIMILARITY", True):
        out = event_repair.repair_array(damaged[:, None].astype(np.float32), RATE, _map(hum, _event(GAP)))[0][:, 0]
    alone = _mono_repair(damaged)
    assert not np.array_equal(alone, _mono_ar(damaged))
    assert np.array_equal(out, alone)


def test_an_anti_phase_stereo_dropout_still_takes_a_copy():
    """Channels in anti-phase do not cancel the shared choice: both take the same stretch, keeping their polarity."""
    clean = _melody()
    stereo = np.stack([clean, -clean], axis=1).astype(np.float32)
    stereo[slice(*GAP)] = 0.0
    with patch.object(cfg, "TWO_PASS_GAP_SIMILARITY", True):
        out = event_repair.repair_array(stereo, RATE, _map(_event(GAP)))[0]
    alone = _mono_repair(stereo[:, 0])
    assert not np.array_equal(alone, _mono_ar(stereo[:, 0]))
    assert np.array_equal(out[:, 0], alone)
    assert np.array_equal(out[:, 1], -alone)
