"""Regression tests for waveform confirmation and bounded verified repair."""

import numpy as np
import pytest

from modules import (
    defect_impulses,
    defect_levels,
    verified_consistency,
    verified_evidence,
    verified_mutes,
    verified_repair,
    verified_settle,
    verified_window,
)
from modules.ear import defect_clip

RATE = 16000


@pytest.mark.parametrize("sign", [1, -1])
def test_distant_rebuild_does_not_clear_an_untouched_plateau(sign):
    audio = np.zeros((4 * RATE, 1), dtype=np.float32)
    audio[100:105] = audio[slice(3 * RATE, 3 * RATE + 5)] = sign * 0.6
    event = _event("clip", 3 * RATE, 3 * RATE + 5)
    before = defect_clip.clip_excess(audio[:, 0], event, RATE, 90)
    repaired = audio.copy()
    # Move the global peak but leave every sample around the second run intact.
    repaired[102] = sign * 0.65
    assert before > 0
    assert verified_repair._score(repaired, event, RATE, 90) == before
    assert defect_clip.clip_excess(repaired[:, 0], event, RATE, 90) == 0
    assert not verified_repair._join_allowed(audio, repaired, event, (3 * RATE, 3 * RATE + 5), RATE)


def test_detector_group_repairs_both_impulses_and_preserves_the_gap():
    rate = 48000
    audio = np.full((2 * rate, 1), 0.001, dtype=np.float32)
    # The detector merges these hits. Neither impulse belongs to the background.
    starts = [rate, rate + 48]
    audio[starts] = 0.6
    events = defect_impulses.click_events(audio[:, 0], rate, 0, (0, len(audio)), 0)
    assert len(events) == 1
    assert [item["start"] for item in verified_evidence.confirmed(events, audio, rate)] == starts
    repaired, _ = verified_repair.repair_array(audio, rate, {"version": 2, "sample_rate": rate, "events": events})
    assert np.allclose(repaired[starts], 0.001, atol=0.0001)
    gap = slice(rate + 10, rate + 38)
    assert np.array_equal(repaired[gap], audio[gap])


def _tone(frequency=310):
    time = np.arange(2 * RATE) / RATE
    return (0.1 * np.sin(2 * np.pi * frequency * time)).astype(np.float32)[:, None]


def _event(kind, start, end, **meta):
    return {"type": kind, "start": start, "end": end, "channel": 0, "severity": 20.0, "meta": meta}


@pytest.mark.parametrize("scale", [0.001, 1.0])
def test_local_confirmation_keeps_the_ringing_tail_and_rejects_a_step(scale):
    audio = _tone()
    audio[4000:] += 0.1
    audio[8000:8004, 0] += [0.35, -0.19, 0.12, -0.041]
    proposals = [_event("click", at, at + 2, peak=at) for at in (4000, 8000)]
    found = verified_evidence.confirmed(proposals, audio * scale, RATE)
    assert verified_evidence._impulse(proposals[1], audio * scale, RATE)["end"] == 8004
    assert found == [{**proposals[1], "end": 8005}]


def test_crackle_proposal_needs_a_train_and_owns_its_members():
    audio = _tone()
    train = _event("crackle", 100, 23000, clicks=8)
    clicks = [_event("click", at, at + 1, peak=at) for at in (600, 900, 1170, 1490)]
    assert not verified_evidence.confirmed([train, *clicks], audio, RATE)
    for click in clicks:
        audio[click["start"]] += 0.4
    assert verified_evidence.confirmed([train, *clicks], audio, RATE) == [{**train, "start": 600, "end": 1491}]


def test_a_near_peak_has_no_plateau():
    audio = _tone()
    event = _event("clip", 300, 304, samples=4)
    assert not verified_evidence.confirmed([event], audio, RATE)
    audio[300:304] = 0.73
    assert verified_evidence.confirmed([event], audio, RATE) == [event]


def test_a_brief_bass_note_does_not_confirm_a_mains_line():
    audio = _tone()
    event = _event("hum", 0, len(audio), spans=2, mains_hz=60)
    audio[:4000] += _tone(60)[:4000]
    assert not verified_evidence.confirmed([event], audio, RATE)
    audio[4000:] += _tone(60)[4000:]
    assert verified_evidence.confirmed([event], audio, RATE) == [event]


def test_prediction_reuse_matches_a_fresh_fit_after_the_gap_changes():
    audio = _tone()
    event = _event("crackle", 900, 1150)
    held = verified_consistency.with_prediction(audio, event, RATE)
    audio[927:930] += 0.2
    assert verified_consistency.cost(audio, held, RATE) == verified_consistency.cost(audio, event, RATE)


def test_copy_search_is_bounded_and_excludes_nearby_damage(monkeypatch):
    audio = np.zeros((60 * RATE, 1), dtype=np.float32)
    gap = _event("dropout", 30 * RATE, 30 * RATE + 400)
    click = _event("click", gap["end"] + 20, gap["end"] + 23)

    def check(window, local, rate, excluded):
        assert len(window) < len(audio)
        assert rate == RATE
        assert (local["end"] + 20, local["end"] + 23) in excluded

    monkeypatch.setattr(verified_repair.verified_copy, "plan_one", check)
    assert verified_repair._copies(audio, [gap, click], RATE) == [None, None]


def test_settling_a_click_only_interpolates_its_post_sample(monkeypatch):
    audio = _tone()
    original = audio.copy()

    def fill(window, start, stop, order):
        assert len(window) < 1024
        assert stop - start == 1
        assert order == 16
        window[:] = 0.75
        return True

    monkeypatch.setattr(verified_settle.event_repair, "interpolate", fill)
    verified_settle._post_one(audio, _event("click", 12000, 12002))
    assert np.flatnonzero(audio != original).tolist() == [12002]


def test_a_digital_hold_does_not_consume_quiet_edges():
    audio = _tone()
    audio[2000:2160] = 0.0001
    event = _event("dropout", 1999, 2164)
    assert verified_evidence.confirmed([event], audio, RATE) == [{**event, "start": 2000, "end": 2160}]


def test_sparse_repair_preserves_the_programme_between_impulses():
    clean = _tone()
    audio = clean.copy()
    for start in (2000, 2490, 2780):
        audio[slice(start, start + 2), 0] += [0.23, -0.12]
    event = _event("crackle", 1900, 2900)
    repaired = verified_evidence.interpolate_train(audio, event, RATE)
    assert np.array_equal(repaired[2010:2480], clean[2010:2480])
    assert np.linalg.norm(repaired - clean) < np.linalg.norm(audio - clean)


def test_long_hum_is_split_without_losing_samples():
    event = _event("hum", 10, RATE * 75 + 11)
    pieces = verified_repair._split_hum(event, RATE)
    assert pieces[0]["start"] == event["start"]
    assert pieces[-1]["end"] == event["end"]
    assert all(piece["end"] - piece["start"] <= RATE * verified_repair.HUM_SPLIT_S for piece in pieces)
    assert all(a["end"] == b["start"] for a, b in zip(pieces, pieces[1:]))


def test_settle_clip_check_retains_channel_extrema_outside_the_window():
    audio = _tone()
    audio[0] = 0.95
    audio[-1] = -0.75
    clip = _event("clip", RATE, RATE + 4)

    def check(window, local, rate, offset, context):
        assert len(window) < len(audio)
        assert local["start"] + context[0] == RATE
        assert context[1] == pytest.approx((0.95, -0.75))
        return 0.0

    assert verified_settle._reader(audio, RATE, 0.0, check)(clip) == 0.0


@pytest.mark.parametrize(("nominal", "drift"), [(50, 0.125), (60, -0.37), (50, 0.5), (60, -0.5)])
def test_mains_phase_walk_survives_confirmation(nominal, drift):
    rate = 48000
    time = np.arange(8 * rate) / rate
    audio = 0.001 * np.sin(2 * np.pi * (nominal + drift) * time[:, None])
    event = _event("hum", 0, len(audio), spans=2, mains_hz=nominal)
    assert verified_evidence.confirmed([event], audio, rate) == [event]


def test_coherent_bass_outside_mains_range_is_rejected():
    audio = _tone(51)
    event = _event("hum", 0, len(audio), spans=2, mains_hz=50)
    assert not verified_evidence.confirmed([event], audio, RATE)


@pytest.mark.parametrize("scale", [1.0, -0.75])
def test_mapped_perturbed_plateau_survives_confirmation(scale):
    audio = scale * np.array([0.4, 0.999, 1.0, 0.9995, 0.4])[:, None]
    peaks = (audio.max(), -audio.min())
    events = defect_levels.clip_events(audio[:, 0], peaks, 0, (0, len(audio)), 0)
    assert len(events) == 1
    assert verified_evidence.confirmed(events, audio, RATE) == events


@pytest.mark.parametrize("samples", [[1, 1, 0.98], [0, 0, 0], [1, 1]])
def test_equal_pair_alone_does_not_confirm_a_plateau(samples):
    event = _event("clip", 0, len(samples), samples=len(samples))
    assert not verified_evidence.confirmed([event], np.array(samples)[:, None], RATE)


def test_disjoint_click_replacement_counts_as_new_inside_fade():
    assert verified_settle._unmatched([(1000, 1002)], [(1200, 1202)]) == 1


@pytest.mark.parametrize("scale", [0.001, 1.0])
def test_adjacent_mapped_clicks_do_not_mask_each_other(scale):
    audio = np.zeros((50000, 2), dtype=np.float32)
    starts = [48000, 48264]
    audio[starts, 0] = scale
    events = [_event("click", at, at + 1, peak=at) for at in starts]
    found = verified_evidence.confirmed(events[::-1], audio, 48000)
    assert sorted(event["start"] for event in found) == starts
    assert not verified_evidence.confirmed(events[:1], audio, 48000)
    events[1]["channel"] = 1
    assert not verified_evidence.confirmed(events, audio, 48000)


@pytest.mark.parametrize("scale", [0.002, 1.0])
def test_coarse_mains_map_keeps_programme_at_both_ends(scale):
    audio = _tone()
    lo, hi = 3 * RATE // 10, 18 * RATE // 10
    audio[lo:hi] += _tone(60)[: hi - lo]
    event = _event("hum", 0, len(audio), spans=4, mains_hz=60)
    assert verified_evidence.confirmed([event], scale * audio, RATE) == [{**event, "start": lo, "end": hi}]


def test_short_and_drifting_mains_keep_their_map():
    audio = _tone(50.7)
    for length in (RATE // 2, len(audio)):
        event = _event("hum", 0, length, spans=2, mains_hz=50)
        assert verified_evidence._tone_edges(event, audio, RATE) == event


@pytest.mark.parametrize("frequency", [50, 60])
@pytest.mark.parametrize("margin_ms", [503, 520, 535, 550, 565, 585, 597])
def test_mains_shoulders_between_detector_blocks(frequency, margin_ms):
    rate = 16000
    margin = round(rate * margin_ms / 1000)
    t = np.arange(4 * rate) / rate
    audio = 0.003 * np.sin(2 * np.pi * 311 * t)
    phase = 2 * np.pi * frequency * t[margin:-margin] + 0.71
    audio[margin:-margin] += 0.05 * np.sin(phase) + 0.025 * np.sin(3 * phase)
    event = _event("hum", 0, len(t), spans=1, mains_hz=frequency)
    found = verified_evidence._tone_edges(event, audio[:, None], rate)
    # Five milliseconds is the permitted repair fade on the clean side.
    for edge in (found["start"], len(t) - found["end"]):
        assert margin - round(0.005 * rate) <= edge <= margin + round(0.02 * rate)


def test_final_clip_has_no_synthetic_neighbour():
    audio = np.full((4 * RATE, 1), 0.79, dtype=np.float32)
    audio[0] = -0.9
    audio[-8:] = 0.8
    event = _event("clip", len(audio) - 8, len(audio))
    low, high = verified_window.bounds(event, RATE, len(audio))
    assert low > 0
    local = verified_window.remap(event, low)
    ctx = (low, verified_repair._peaks(audio, 0))
    whole = defect_clip.clip_excess(audio[:, 0], event, RATE, 100)
    assert verified_repair._score(audio[low:high], local, RATE, 100, ctx) == whole


def test_inverted_stereo_mute_reaches_repair():
    rate = 48000
    tone = 0.2 * np.sin(2 * np.pi * 1000 * np.arange(rate) / rate)
    live = np.column_stack((tone, -tone)).astype(np.float32)
    audio = live.copy()
    audio[24001:24097] = 0
    events = verified_mutes.missing(audio, rate, [])
    assert len(events) == 1
    assert verified_repair._audible_events(audio, events, rate, 100, {}) == events
    assert verified_repair._score(live, events[0], rate, 100) == 0
