"""Regression cases for fallback repairs on one channel and bounded edge retries."""

import numpy as np
import pytest

from modules import verified_attempts, verified_consistency, verified_copy, verified_hum, verified_repair, verified_settle

RATE = 8000


def _tone():
    wave = 0.1 * np.sin(2 * np.pi * 311 * np.arange(RATE) / RATE)
    return np.column_stack((wave, wave)).astype(np.float32)


def test_global_hum_fit_only_subtracts_the_mapped_channel():
    clean = _tone()
    damaged = clean.copy()
    damaged[:, 1] += 0.2 * np.sin(2 * np.pi * 50 * np.arange(RATE) / RATE)
    event = {"type": "hum", "start": 0, "end": RATE, "channel": 1, "meta": {"mains_hz": 50}}
    result = verified_hum.repair_span_global(damaged, event, RATE)
    np.testing.assert_array_equal(result[:, 0], clean[:, 0])
    assert np.std(result[500:-500, 1] - clean[500:-500, 1]) < 0.01
    assert verified_hum.repair_span_global(damaged, dict(event, end=2), RATE) is damaged


def test_crackle_retry_clears_a_spike_on_one_track():
    damaged = 0.1 * _tone()
    damaged[3000] = 0.9
    event = {"type": "crackle", "start": 2900, "end": 3100, "channel": 0}
    result = verified_attempts._leftover_after(None, damaged, event, RATE)
    assert abs(result[3000, 0]) < 0.2
    np.testing.assert_array_equal(result[:, 1], damaged[:, 1])
    assert verified_attempts._fill_leftover_clicks(np.zeros_like(damaged), event, RATE) is None


@pytest.mark.parametrize("kind", ["crackle", "clip"])
@pytest.mark.parametrize("accept", [False, True])
def test_rejected_edge_trials_do_not_leak_into_the_render(monkeypatch, kind, accept):
    source = _tone()
    repaired = source.copy()
    repaired[3000:3010, 0] = 0.8
    event = {"type": kind, "start": 3000, "end": 3010, "channel": 0}
    track = verified_settle._track(source, [event], RATE, 100)
    held = verified_settle._look(track, repaired)
    monkeypatch.setattr(
        verified_settle, "_accepted", lambda track, _held, trial, _allowed: verified_settle._look(track, trial) if accept else None
    )
    retry = verified_settle._clip_edges if kind == "clip" else verified_settle._crackle_edges
    result = retry(track, held, None, [event]).audio
    assert (result is not repaired) == accept
    np.testing.assert_array_equal(result[:, 1], source[:, 1])
    np.testing.assert_array_equal(result[:2988], source[:2988])
    np.testing.assert_array_equal(result[3022:], source[3022:])
    np.testing.assert_array_equal(repaired[3000:3010, 0], np.float32(0.8))


def test_wide_crackle_repair_is_limited_to_the_extended_interval(monkeypatch):
    audio = _tone()
    event = {"type": "crackle", "start": 2, "end": 8}
    monkeypatch.setattr(verified_attempts, "_declick_passes", lambda window, *_: np.zeros_like(window))
    result = verified_settle._wide_crackle(audio, [event], RATE, 4, 2.0, 1)
    np.testing.assert_array_equal(result[:12], 0)
    np.testing.assert_array_equal(result[12:], audio[12:])


def test_copy_refuses_unrelated_events_and_damaged_donors():
    audio = _tone()
    gap = {"type": "dropout", "channel": 1, "start": 2000, "end": 2040}
    clip = {"type": "clip", "start": 0, "end": len(audio)}
    assert verified_copy.plans(audio, [gap, clip], RATE) == [None, None]
    assert verified_copy.plan_one(audio, dict(gap, channel=2), RATE) is None
    np.testing.assert_array_equal(verified_copy._envelope(np.array([-0.5]), 8), [0.5])


def test_copy_rejects_an_unreadable_or_silent_match():
    silence = np.zeros(RATE)
    assert verified_copy._score_at(silence, 2000, 2040, RATE, 0) is None
    assert verified_copy._score_at(silence, 2000, 2040, RATE, 5000) is None
    best = verified_copy._keep_refine(silence, 2000, 2040, RATE, 5000, [], 7000, 0.8)
    assert best == (7000, 0.8)


def test_consistency_on_empty_or_boundary_spans():
    audio = np.zeros(100)
    assert verified_consistency.cost(audio, {"type": "hum", "start": 0, "end": 100}, RATE) == 0
    assert verified_consistency._energy_mismatch(audio, 5, 5) == 0
    assert verified_consistency._ar_mismatch(audio, {"start": 5, "end": 5}, RATE) == 0
    assert verified_consistency._ar_mismatch(audio, {"start": 0, "end": 5, "_prediction": None}, RATE) == 0


def test_clip_guard_rejects_a_discontinuous_rebuild():
    audio = _tone()
    trial = audio.copy()
    trial[3000:3010] = 0.99
    event = {"type": "clip", "start": 3000, "end": 3010}
    assert not verified_consistency.clip_ok(audio, trial, event, RATE)


def test_still_audible_train_retries_and_retains_source_when_every_join_fails(monkeypatch):
    audio = _tone()
    event = {"type": "crackle", "start": 2000, "end": 2040, "channel": None}
    monkeypatch.setattr(verified_repair, "_score", lambda *_: 1.0)
    monkeypatch.setattr(verified_repair, "_join_allowed", lambda *_: False)
    monkeypatch.setattr(verified_attempts, "attempts", lambda *_: [audio.copy()])
    monkeypatch.setattr(verified_attempts, "_fill_leftover_clicks", lambda trial, *_: trial.copy())
    result, score = verified_repair._best_attempt(audio, event, RATE, 100)
    assert result is audio
    assert score == 1.0


def test_unusable_copy_never_overrides_an_existing_attempt():
    audio = _tone()
    event = {"type": "dropout", "start": 2000, "end": 2040}
    held = (audio, 1.0, 0.1, 0)
    wrong_size = np.zeros((39, 2))
    assert verified_repair._prefer_copy(audio, event, RATE, 100, wrong_size, held, None) is held


def test_less_consistent_clip_is_rolled_back():
    audio = _tone()
    event = {"type": "clip", "start": 2000, "end": 2040}
    trial = audio.copy()
    trial[2000:2040] = 0.99
    result, _ = verified_repair._clip_or_best(audio, event, RATE, 100, (trial, 0.0, 0, 40), None)
    assert result is audio


@pytest.mark.parametrize("changed", [1, 2, 3])
def test_equal_residual_prefers_the_smaller_edit_before_the_lower_cost(changed):
    held = (None, 1.0, 0.1, 2)
    assert verified_repair._beats((None, 1.0, 0.05, changed), held) == (changed <= 2)
    assert not verified_repair._beats((None, 2.0, 0.0, changed), held)


@pytest.mark.parametrize("sign", [1, -1])
def test_crest_projection_keeps_saturation_and_moves_the_unsaturated_shoulder(sign):
    audio = sign * np.array([0.6, 0.6, 0.6, 0.599])
    prediction = sign * np.array([0.57, 0.7, 0.58, 0.59])
    verified_attempts._project_crest(audio, prediction)
    np.testing.assert_allclose(audio, sign * np.array([0.6, 0.7, 0.6, 0.59]))


def test_predicted_crest_uses_only_the_named_channel(monkeypatch):
    audio = _tone()
    audio[3000:3010] = 0.6
    event = {"type": "clip", "channel": 1, "start": 3000, "end": 3010}
    monkeypatch.setattr(verified_consistency, "_predict", lambda *_: np.full(10, 0.7))
    trial = verified_attempts.predict_crest(audio, event, RATE)
    np.testing.assert_array_equal(trial[:, 0], audio[:, 0])
    np.testing.assert_allclose(trial[3001:3009, 1], 0.7)
    np.testing.assert_allclose(audio[3001:3009, 1], 0.6)
