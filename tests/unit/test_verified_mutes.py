"""Short digital mutes in verified repair with an ordinary pass-one map."""

import numpy as np

from modules import verified_mutes, verified_repair

RATE = 16000


def _programme():
    time = np.arange(2 * RATE) / RATE
    wave = 0.15 * np.sin(2 * np.pi * 311 * time) + 0.003
    return np.column_stack((wave, wave)).astype(np.float32)


def test_unmapped_mute_across_block_boundary_is_repaired_once():
    audio = _programme()
    start, stop = RATE - 11, RATE + 24
    audio[start:stop] = 0
    events = verified_mutes.missing(audio, RATE, [])
    assert [(event["start"], event["end"]) for event in events] == [(start, stop)]
    assert not verified_mutes.missing(audio, RATE, events)
    repaired, kept = verified_repair.repair_array(audio, RATE, {"version": 2, "sample_rate": RATE, "events": []})
    assert kept == 1
    assert np.any(repaired[start:stop])
    np.testing.assert_array_equal(repaired[:start], audio[:start])
    np.testing.assert_array_equal(repaired[stop:], audio[stop:])


def test_only_bounded_all_channel_gaps_with_live_flanks_qualify():
    audio = _programme()
    audio[:100] = 0
    audio[200:250, 0] = 0
    audio[400:410] = 0
    audio[600:650, 1] = -audio[600:650, 0]
    audio[700:1200] *= 1e-5
    audio[1200:1250] = 0
    audio[2000:9000] = 0
    audio[-100:] = 0
    assert not verified_mutes.missing(audio, RATE, [])
