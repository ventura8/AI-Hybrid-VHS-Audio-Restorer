"""An edge run of hum judged against the tape's hum elsewhere (modules/hum_subtract.py, review round 7).

30 s at 16 kHz, noise 0.003. Round 6 held an edge run to 0.2 Hz from 50 or 60 Hz and to -34 dBFS: hum at 0.03
(-30 dBFS) and hum at 50.25 Hz were left whole, a loud note at one end cancelled hum at the other, and a quiet note on
50 Hz was taken. The run is now hum only where a hum measured on another span of the tape agrees in fundamental and
level.
"""

import tracemalloc

import numpy as np
import pytest
import scipy.ndimage
import scipy.signal
import soundfile as sf

from modules import defect_span_apply, hum_subtract

RATE = 16000
SECONDS = 30.0


def _time():
    return np.arange(int(SECONDS * RATE)) / RATE


def _series(hz, level, gate, falling=False):
    clock = _time()
    return gate * sum((level / k if falling else level) * np.sin(2 * np.pi * hz * k * clock + 0.3 * k) for k in (1, 2, 3))


def _noise(seed=1):
    return 0.003 * np.random.default_rng(seed).standard_normal(int(SECONDS * RATE))


def _evidence(hz, level, mains=50.0):
    """The tape's hum read on another span carrying it throughout."""
    return [hum_subtract.tape_evidence(_series(hz, level, 1.0) + _noise(5), RATE, mains)]


def _removed_db(reference, estimate, mask):
    left = reference[mask] - (0.0 if estimate is None else estimate[mask])
    return 10 * np.log10(np.mean(left**2) / np.mean(reference[mask] ** 2))


@pytest.mark.parametrize("level", [0.01, 0.03, 0.05])
def test_loud_transfer_hum_at_an_end_is_removed(level):
    """p1: hum at -40 to -26 dBFS on the last 6 s; round 6 left everything over -34 dBFS whole."""
    gate = _time() >= 24.0
    hum = _series(50.0, level, gate)
    estimate = hum_subtract.estimate_hum(hum + _noise(), RATE, 50.0, _evidence(50.0, level))
    assert _removed_db(hum, estimate, gate) <= -20.0


def test_a_note_at_one_end_does_not_cancel_hum_at_the_other():
    clock = _time()
    hum = _series(50.0, 0.003, clock < 6.0)
    note = _series(50.0, 0.03, clock >= 21.0, falling=True)
    estimate = hum_subtract.estimate_hum(hum + note + _noise(), RATE, 50.0, _evidence(50.0, 0.003))
    assert _removed_db(hum, estimate, clock < 6.0) <= -20.0
    assert _removed_db(note, estimate, clock >= 21.0) >= -0.1


def test_hum_shifted_by_the_transport_speed_is_removed():
    gate = _time() >= 24.0
    hum = _series(50.25, 0.003, gate)
    signal = hum + _noise()
    assert _removed_db(hum, hum_subtract.estimate_hum(signal, RATE, 50.0, _evidence(50.25, 0.003)), gate) <= -20.0


@pytest.mark.parametrize("evidence", ["absent", "shifted", "sixty"])
def test_a_quiet_note_on_the_mains_is_kept_when_the_tape_hum_is_elsewhere_or_absent(evidence):
    """G1 tuned +35 cents sits on 50.0 Hz; a quiet one at the hum's level was taken whole in round 6."""
    readings = {"absent": [], "shifted": _evidence(50.25, 0.003), "sixty": _evidence(60.0, 0.003, 60.0)}
    gate = _time() >= 21.0
    note = _series(50.0, 0.005, gate, falling=True)
    estimate = hum_subtract.estimate_hum(note + _noise(), RATE, 50.0, readings[evidence])
    assert _removed_db(note, estimate, gate) >= -0.1


def test_a_note_far_louder_than_the_tape_hum_is_kept():
    gate = _time() >= 21.0
    note = _series(50.0, 0.03, gate, falling=True)
    estimate = hum_subtract.estimate_hum(note + _noise(), RATE, 50.0, _evidence(50.0, 0.003))
    assert _removed_db(note, estimate, gate) >= -0.1


def test_a_span_without_hum_reads_no_evidence():
    assert hum_subtract.tape_evidence(_noise(), RATE, 50.0) is None
    assert hum_subtract.tape_evidence(np.zeros(100), RATE, 50.0) is None


def _old_block_spectrum(signal, rate):
    length = int(min(len(signal), hum_subtract.SPECTRUM_SAMPLES))
    freqs, _times, frames = scipy.signal.spectrogram(signal, rate, nperseg=length, noverlap=length // 2)
    size = max(1, min(frames.shape[1], int(round(hum_subtract.LOCAL_BLOCK_S * rate / max(1, length - length // 2)))))
    return freqs, np.max(scipy.ndimage.median_filter(frames, size=(1, size), mode="nearest"), axis=1)


@pytest.mark.parametrize("seconds", [0.5, 30.0, 150.0])
def test_the_chunked_block_spectrum_matches_the_whole_read(seconds):
    rate = 44100
    signal = 0.01 * np.random.default_rng(3).standard_normal(int(seconds * rate))
    signal += 0.003 * np.sin(2 * np.pi * 50.0 * np.arange(len(signal)) / rate) * (np.arange(len(signal)) > len(signal) // 2)
    freqs, psd = hum_subtract.block_spectrum(signal, rate)
    old_freqs, old_psd = _old_block_spectrum(signal, rate)
    assert np.array_equal(freqs, old_freqs)
    live = old_psd > 0
    assert np.max(np.abs(10 * np.log10(psd[live] / old_psd[live]))) <= 1e-6


def _peak_bytes(seconds, rate=48000):
    signal = 0.003 * np.random.default_rng(4).standard_normal(int(seconds * rate))
    tracemalloc.start()
    hum_subtract.block_spectrum(signal, rate)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak


def test_the_block_spectrum_memory_does_not_grow_with_the_span():
    """The whole read held about 2.3 MB a second at 48 kHz (8.3 GB an hour); 4 min took about 550 MB."""
    short, long = _peak_bytes(60.0), _peak_bytes(240.0)
    assert long <= 64e6, long
    assert long <= 1.25 * short, (short, long)


def test_the_stage_reads_the_evidence_on_the_other_spans_only(tmp_path):
    path = tmp_path / "tape.wav"
    clock = _time()
    hum = _series(50.0, 0.003, clock >= 24.0)
    sf.write(path, np.stack([hum + _noise(), _series(50.0, 0.003, 1.0) + _noise(5)]).ravel(), RATE, subtype="FLOAT")
    whole = int(SECONDS * RATE)
    edge = defect_span_apply.Span(0, whole, (0,), meta={"mains_hz": 50.0})
    other = defect_span_apply.Span(whole, 2 * whole, (0,), meta={"mains_hz": 50.0})
    evidence = hum_subtract.file_evidence(path, [edge, other], None)
    assert len(evidence.near(edge, 0)) == 1
    assert not evidence.near(other, 0)
    signal = hum + _noise()
    assert hum_subtract._estimator(None, evidence)(signal, 0, whole, RATE, edge) is not None
    assert hum_subtract._estimator(None, evidence)(signal, 0, whole, RATE, other) is None
