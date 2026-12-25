"""Clipped runs and dropouts of the defect map (modules/defect_levels.py)."""

import numpy as np
import pytest

from modules import defect_impulses, defect_levels, defect_map
from tests.unit.defect_audio import RATE, SEEDS, clipped, column, fields, found, noise, recall, with_dropouts


def test_clipped_runs_found_per_channel_with_their_depth(tmp_path):
    hits = total = 0
    for seed in SEEDS:
        audio = clipped(seed, 2)
        audio[:, 1] *= 0.4
        clips = found(tmp_path, audio, "clip")
        truth = _clipped_runs(audio[:, 0])
        hits += recall(truth, clips)
        total += len(truth)
        assert {event["channel"] for event in clips} == {0}
        assert np.all((column(clips, "severity") > 0.0) & (column(clips, "severity") < 10.0))
    assert hits / total >= 0.95


def _clipped_runs(samples):
    return [(lo, hi) for lo, hi in defect_impulses.true_runs(np.abs(samples) >= 0.985) if hi - lo >= 3]


def test_clip_rule_skips_quiet_channels_and_round_crests():
    assert not defect_levels.clip_events(np.full(100, 0.2), (0.2, 0.2), 0, (0, 100), 0)
    crest = np.sin(2 * np.pi * 1000.0 * np.arange(441) / RATE)
    assert not defect_levels.clip_events(crest, (1.0, 1.0), 0, (0, 441), 0)


def test_clip_event_span_and_depth():
    flat = np.concatenate([[0.5, 0.9], np.full(5, 1.0), [0.9, 0.5]])
    events = defect_levels.clip_events(flat, (1.0, 0.0), 10, (0, 100), 1)
    assert fields(events, "start", "end", "channel") == [(12, 17, 1)]
    assert events[0]["severity"] == pytest.approx(20 * np.log10(1.0 + 0.1 * 5 / 4.0))
    assert not defect_levels.clip_events(flat, (1.0, 0.0), 0, (5, 10), 1)


def test_alternating_peaks_are_not_a_plateau():
    assert not defect_levels.clip_events([0, 1, -1, 1, 0], (1, 1), 0, (0, 5), 0)


@pytest.mark.parametrize("sign", [-1, 1])
def test_plateau_between_opposite_peaks_keeps_its_edge_slope(sign):
    samples = [0, -sign, sign, sign, sign, -sign, 0]
    events = defect_levels.clip_events(samples, (1, 1), 0, (0, len(samples)), 0)
    assert fields(events, "start", "end") == [(2, 5)]
    assert events[0]["severity"] == pytest.approx(20 * np.log10(1.0 + 2.0 * 3 / 4.0))


def test_each_polarity_clips_at_its_own_level():
    samples = np.concatenate([[0.0, -0.5], np.full(4, -0.8), [-0.5, 0.0, 0.6, 1.0, 0.6]])
    events = defect_levels.clip_events(samples, (1.0, 0.8), 0, (0, len(samples)), 0)
    assert fields(events, "start", "end") == [(2, 6)]


def test_clip_depth_at_the_buffer_edges():
    assert defect_levels._clip_depth_db(np.ones(4), 0, 4) == pytest.approx(0.0)


def _dropout_reading(tmp_path, seed):
    """(hits, holes, events, the shallowest depth) for one seed; every dropout is read on the mono mix."""
    audio, truth = with_dropouts(seed)
    dropouts = found(tmp_path, audio, "dropout")
    assert {event["channel"] for event in dropouts} == {None}
    return recall(truth, dropouts), len(truth), len(dropouts), column(dropouts, "severity").min()


def test_dropouts_recall_and_depth(tmp_path):
    hits, holes, events, depths = np.array([_dropout_reading(tmp_path, seed) for seed in SEEDS], dtype=np.float64).T
    assert hits.sum() / holes.sum() >= 0.95
    assert np.all(events <= holes)
    assert depths.min() >= defect_levels.DROPOUT_DEPTH_DB


def test_a_long_mute_reads_against_the_tape_floor(tmp_path):
    audio = noise(5)
    audio[slice(4 * RATE, 7 * RATE)] = 0.0
    dropouts = found(tmp_path, audio, "dropout")
    covered = sum(max(0, min(e["end"], 7 * RATE) - max(e["start"], 4 * RATE)) for e in dropouts)
    assert covered >= 0.95 * 3 * RATE


def test_dropout_rule_on_a_buffer_shorter_than_a_frame():
    assert not defect_levels.dropout_events(np.zeros(10), RATE, 0, (0, 10))
    assert defect_levels._tape_floor(np.full(4, -100.0)) == defect_levels.LEVEL_FLOOR_DBFS
    assert len(defect_levels._local_floor(np.zeros(10), RATE, 3, 88)) == 3


def test_a_short_digital_mute_hole_is_kept_and_a_bass_trough_is_not():
    frame = max(1, int(defect_levels.DROPOUT_FRAME_S * RATE))
    mute, trough, mask = _short_hole_levels()
    assert defect_levels._holes(mask, 0, frame, (0, 8 * frame), mute) == [(3, 4)]
    assert defect_levels._holes(mask, 0, frame, (0, 8 * frame), trough) == []


def _short_hole_levels():
    """`(mute levels, trough levels, one-frame mask)` for the short-hole rule."""
    levels = np.full(8, -30.0)
    mute, trough = levels.copy(), levels.copy()
    mute[3] = defect_levels.LEVEL_FLOOR_DBFS
    trough[3] = -45.0
    mask = np.zeros(8, dtype=bool)
    mask[3] = True
    return mute, trough, mask


def test_silent_window_checks_every_channel_including_trailing_samples():
    frame = max(1, int(defect_levels.DROPOUT_FRAME_S * RATE))
    stereo = np.zeros((10 * frame + 10, 2))
    windows = []
    defect_levels.dropout_events(stereo.mean(axis=1), RATE, 0, (0, len(stereo)), windows, stereo)
    stereo[-5:] = (0.125, -0.125)
    defect_levels.dropout_events(stereo.mean(axis=1), RATE, 0, (0, len(stereo)), windows, stereo)
    assert windows == [(0, 10 * frame + 10), (0, 10 * frame + 5)]


def test_short_mute_is_exclusive_to_verified_maps(monkeypatch):
    samples = np.tile([0.032, -0.032], 48000)
    samples[48000:48096] = 0
    monkeypatch.setattr(defect_levels.cfg, "TWO_PASS_VERIFIED_REPAIR", False)
    ordinary = defect_map.settings_digest()
    assert not defect_levels.dropout_events(samples, 48000, 0, (0, len(samples)))
    monkeypatch.setattr(defect_levels.cfg, "TWO_PASS_VERIFIED_REPAIR", True)
    assert ordinary != defect_map.settings_digest()
    events = defect_levels.dropout_events(samples, 48000, 0, (0, len(samples)))
    assert [(e["start"], e["end"]) for e in events] == [(48000, 48096)]
