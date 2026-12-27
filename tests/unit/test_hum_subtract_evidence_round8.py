"""The tape's hum evidence for an edge run (modules/hum_subtract.py, review round 8).

Round 7 matched an edge run at 0.12 Hz and 6 dB against the 12 longest hum spans wherever they sat, on any channel,
and took a held bass note as evidence. Evidence is now read on the nearest spans either side on the run's channel, the
tolerance grows with the time between them, the level may change between scenes, and evidence must look like hum.
"""

import numpy as np
import pytest
import soundfile as sf

from modules import defect_span_apply, hum_subtract

RATE = 16000
SECONDS = 30.0


def _time(seconds=SECONDS):
    return np.arange(int(seconds * RATE)) / RATE


def _series(hz, level, gate, seconds=SECONDS):
    clock = _time(seconds)
    return gate * sum(level * np.sin(2 * np.pi * hz * k * clock + 0.3 * k) for k in (1, 2, 3))


def _noise(seed=1, seconds=SECONDS):
    return 0.003 * np.random.default_rng(seed).standard_normal(int(seconds * RATE))


def _removed_db(reference, estimate, mask):
    left = reference[mask] - (0.0 if estimate is None else estimate[mask])
    return 10 * np.log10(np.mean(left**2) / np.mean(reference[mask] ** 2))


def _edge_run(hz, level):
    gate = _time() >= 24.0
    return _series(hz, level, gate), gate


def test_drift_over_an_hour_is_accepted():
    """Hum at 50.15 Hz judged against hum at 50.0 Hz measured an hour away."""
    reading = hum_subtract.tape_evidence(_series(50.0, 0.003, 1.0) + _noise(5), RATE, 50.0)
    hum, gate = _edge_run(50.15, 0.003)
    estimate = hum_subtract.estimate_hum(hum + _noise(), RATE, 50.0, [(*reading, 3600.0)])
    assert _removed_db(hum, estimate, gate) <= -20.0


def test_drift_is_refused_next_to_the_evidence():
    reading = hum_subtract.tape_evidence(_series(50.0, 0.003, 1.0) + _noise(5), RATE, 50.0)
    hum, gate = _edge_run(50.15, 0.003)
    assert hum_subtract.estimate_hum(hum + _noise(), RATE, 50.0, [(*reading, 10.0)]) is None


def test_the_tolerance_is_bounded():
    assert hum_subtract.f0_tolerance(50.0, 0.0) == pytest.approx(0.12)
    assert hum_subtract.f0_tolerance(50.0, 1e6) == pytest.approx(0.12 + 0.15)


@pytest.mark.parametrize("level", [0.001, 0.0053])
def test_a_level_change_between_scenes_is_accepted(level):
    """-9.5 and +5 dB from the hum measured elsewhere; round 7 refused -9.5 dB."""
    reading = hum_subtract.tape_evidence(_series(50.0, 0.003, 1.0) + _noise(5), RATE, 50.0)
    hum, gate = _edge_run(50.0, level)
    estimate = hum_subtract.estimate_hum(hum + 0.1 * _noise() * level / 0.003, RATE, 50.0, [reading])
    assert _removed_db(hum, estimate, gate) <= -20.0


def test_a_held_bass_note_is_not_evidence():
    """The review's probe: a steady 49.9/99.8 Hz note over 20 s."""
    clock = _time(20.0)
    note = 0.05 * np.sin(2 * np.pi * 49.9 * clock) + 0.02 * np.sin(2 * np.pi * 99.8 * clock)
    assert hum_subtract.tape_evidence(note + _noise(seconds=20.0), RATE, 50.0) is None


def test_a_note_with_onset_and_decay_is_not_evidence():
    clock = _time(20.0)
    envelope = np.clip(clock / 0.05, 0, 1) * np.exp(-clock / 4.0)
    note = envelope * _series(50.0, 0.03, 1.0, 20.0)
    assert hum_subtract.tape_evidence(note + _noise(seconds=20.0), RATE, 50.0) is None


def test_hum_through_programme_pauses_is_evidence():
    clock = _time(20.0)
    speech = 0.05 * (np.sin(2 * np.pi * 0.4 * clock) > 0) * np.sin(2 * np.pi * 440.0 * clock)
    reading = hum_subtract.tape_evidence(_series(50.0, 0.003, 1.0, 20.0) + speech + _noise(seconds=20.0), RATE, 50.0)
    assert reading is not None
    assert reading[0] == pytest.approx(50.0, abs=0.01)


def _stereo_tape(tmp_path, left, right):
    path = tmp_path / "tape.wav"
    sf.write(path, np.stack([left, right], axis=1), RATE, subtype="FLOAT")
    return path


def test_the_left_hum_does_not_approve_a_right_edge(tmp_path):
    whole = int(SECONDS * RATE)
    hum, gate = _edge_run(50.0, 0.003)
    left = np.concatenate([_noise(2), _series(50.0, 0.003, 1.0) + _noise(5)])
    right = np.concatenate([hum + _noise(), _noise(6)])
    path = _stereo_tape(tmp_path, left, right)
    edge = defect_span_apply.Span(0, whole, (1,), meta={"mains_hz": 50.0})
    other = defect_span_apply.Span(whole, 2 * whole, (0, 1), meta={"mains_hz": 50.0})
    evidence = hum_subtract.file_evidence(path, [edge, other], None)
    assert len(evidence.near(edge, 0)) == 1
    assert not evidence.near(edge, 1)
    estimate = hum_subtract._estimator(None, evidence)
    assert estimate(hum + _noise(), 0, whole, RATE, edge) is None


def test_a_span_on_the_other_channel_at_the_same_time_is_not_evidence(tmp_path):
    whole = int(SECONDS * RATE)
    hum, _gate = _edge_run(50.0, 0.003)
    path = _stereo_tape(tmp_path, hum + _noise(), _series(50.0, 0.003, 1.0) + _noise(5))
    edge = defect_span_apply.Span(0, whole, (0,), meta={"mains_hz": 50.0})
    beside = defect_span_apply.Span(0, whole, (1,), meta={"mains_hz": 50.0})
    evidence = hum_subtract.file_evidence(path, [edge, beside], None)
    assert not evidence.near(edge, 0)
    assert not evidence.near(edge, 1)


def _consecutive(length, count):
    return [defect_span_apply.Span(k * length, (k + 1) * length, (0,), meta={"mains_hz": 50.0}) for k in range(count)]


def test_the_nearest_span_on_each_side_is_read_once(tmp_path):
    whole = int(SECONDS * RATE)
    hum_left = _series(50.0, 0.003, 1.0) + _noise(5)
    path = tmp_path / "tape.wav"
    sf.write(path, np.concatenate([hum_left, _noise(2), hum_left, _noise(3)]), RATE, subtype="FLOAT")
    found = _consecutive(whole, 4)
    evidence = hum_subtract.file_evidence(path, found, None)
    near = evidence.near(found[1], 0)
    assert np.array(near)[:, 2].tolist() == pytest.approx([30.0, 30.0])
    assert len(evidence.cache) == 2
    evidence.near(found[1], 0)
    assert len(evidence.cache) == 2
    assert evidence.near(found[3], 0)[0][2] == pytest.approx(30.0)


def test_each_estimate_sees_its_own_channel():
    span = defect_span_apply.Span(0, 4, (0, 1))
    block = np.zeros((4, 2))
    jobs = defect_span_apply._channel_jobs(block, 0, 4, RATE, span)
    assert [job[4].channels for job in jobs] == [(0,), (1,)]
