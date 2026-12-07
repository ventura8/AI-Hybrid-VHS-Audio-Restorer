"""The defect map's events follow the azimuth delay the pre-conditioning applied (`modules/azimuth_shift.py`)."""

import numpy as np

from modules import azimuth_shift, cathar_spans, defect_span_apply, event_repair

RATE = 44100


def _map(*events):
    return {"version": 2, "sample_rate": RATE, "events": list(events)}


def _strategy(delay_ms, defect_map):
    return {"precondition_filters": {"azimuth_delay_ms": delay_ms}, "defect_map": defect_map}


def test_the_delays_follow_adelays_sign_and_rounding():
    assert azimuth_shift.channel_delays(_strategy(0.5, None)) == (22, 0)
    assert azimuth_shift.channel_delays(_strategy(-1.0, None)) == (0, 44)
    assert azimuth_shift.channel_delays({}) == (0, 0)
    assert azimuth_shift.channel_delays(None) == (0, 0)


def test_without_a_delay_the_map_is_the_same_object():
    defect_map = _map({"type": "click", "start": 10, "end": 14, "channel": 0})
    assert azimuth_shift.shift_map(defect_map, _strategy(0.0, defect_map)) is defect_map
    assert azimuth_shift.shift_map(None, _strategy(0.5, None)) is None


def test_each_channel_moves_by_its_own_delay_and_a_mix_event_splits():
    defect_map = _map(
        {"type": "click", "start": 100, "end": 104, "channel": 0},
        {"type": "click", "start": 200, "end": 204, "channel": 1},
        {"type": "dropout", "start": 300, "end": 340, "channel": None},
        "junk",
    )
    events = azimuth_shift.shift_map(defect_map, _strategy(0.5, defect_map))["events"]
    spans = [(event["start"], event["channel"]) for event in events if isinstance(event, dict)]
    assert spans == [(122, 0), (200, 1), (322, 0), (300, 1)]
    assert "junk" in events


def test_the_delay_is_scaled_to_the_map_s_own_rate():
    """adelay's 22 samples at 44.1 kHz are 24 at a 48 kHz map and 11 at 22.05 kHz; 44.1 kHz keeps them."""
    for rate, moved in ((48000, 124), (22050, 111), (RATE, 122)):
        defect_map = {**_map({"type": "click", "start": 100, "end": 104, "channel": 0}), "sample_rate": rate}
        assert azimuth_shift.shift_map(defect_map, _strategy(0.5, defect_map))["events"][0]["start"] == moved
    assert azimuth_shift.at_map_rate((22, 0), {"sample_rate": "x"}) == (22, 0)


def _clicked(delay):
    """Two channels of a 300 Hz tone, a click at 20000 on the left, the left then delayed by `delay` samples."""
    tone = 0.2 * np.sin(2.0 * np.pi * 300.0 * np.arange(RATE) / RATE)
    left = tone.copy()
    left[20000:20004] += 0.8
    return np.stack([np.concatenate([np.zeros(delay), left[: RATE - delay]]), tone], axis=1).astype(np.float32)


def test_apl_event_repair_lands_on_the_delayed_click():
    defect_map = _map({"type": "click", "start": 20000, "end": 20004, "channel": 0})
    audio = _clicked(22)
    repaired, count = event_repair.repair_array(audio, RATE, event_repair.active_map(_strategy(0.5, defect_map)))
    assert count == 1
    assert np.max(np.abs(repaired[20015:20035, 0])) < 0.3
    unshifted, _count = event_repair.repair_array(audio, RATE, defect_map)
    assert np.max(np.abs(unshifted[20015:20035, 0])) > 0.5


def test_cathar_spans_and_the_span_repairs_read_the_shifted_map():
    defect_map = _map(
        {"type": "click", "start": 20000, "end": 20004, "channel": 0}, {"type": "buzz", "start": 5, "end": 9, "channel": None}
    )
    strategy = _strategy(-0.5, defect_map)
    with cathar_spans.active(event_repair.active_map(strategy)):
        pad = cathar_spans.azimuth_pad(RATE)
        assert cathar_spans._spans("declick", RATE, RATE, 2) == [(20000 - pad, 20004 + pad, (0,))]
    buzz = defect_span_apply.spans(defect_span_apply.load(strategy), "buzz", RATE, RATE, 2)
    assert [(span.start, span.channels) for span in buzz] == [(5, (0,)), (27, (1,))]
    assert event_repair.strategy_map(None) is None
