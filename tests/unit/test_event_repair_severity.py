"""The repair reads each kind's map severity on 0-1 (`event_repair.SEVERITY_SCALES`), not the detector's raw unit."""

import numpy as np
import pytest
import soundfile as sf

from modules import defect_impulses, defect_levels, defect_map, event_repair, utils

RATE = 44100


@pytest.fixture(autouse=True)
def _quiet_log(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "LOG_FILE", tmp_path / "session_log.txt")


def _tape(seconds=6.0):
    """A 330 Hz tone over hiss with a click at 1 s, a softer click at 2 s, a clipped crest burst at 3 s and a hole at
    4.5 s."""
    rng = np.random.default_rng(7)
    t = np.arange(int(seconds * RATE)) / RATE
    audio = 0.2 * np.sin(2 * np.pi * 330.0 * t) + rng.normal(0.0, 3e-3, len(t))
    audio[RATE] += 0.6
    audio[2 * RATE] += 0.08
    burst = slice(3 * RATE, 3 * RATE + 2000)
    audio[burst] *= 4.0
    audio[burst] = np.clip(audio[burst], -0.6, 0.6)
    hole = slice(int(4.5 * RATE), int(4.5 * RATE) + 441)
    audio[hole] *= 3e-3
    return audio


def _assert_raw_readings_in_detector_units(by_kind):
    assert {"click", "clip", "dropout"} <= set(by_kind)
    # The raw readings are the detectors' units: sigmas over 10, dB.
    assert all(event["severity"] >= defect_impulses.CLICK_THRESHOLD for event in by_kind["click"])
    assert all(event["severity"] >= defect_levels.DROPOUT_DEPTH_DB for event in by_kind["dropout"])


def _by_kind(events):
    by_kind = {}
    for event in events:
        by_kind.setdefault(event["type"], []).append(event)
    return by_kind


def _assert_on_zero_to_one_and_not_clamped(events, kind):
    severities = [event_repair.severity_of(event) for event in events]
    assert all(0.0 <= value <= 1.0 for value in severities), kind
    # Before the scales every one of them clamped to 1.
    assert min(severities) < 1.0, kind


def test_real_map_events_land_inside_zero_to_one(tmp_path):
    wav = tmp_path / "tape.wav"
    sf.write(str(wav), np.stack([_tape()] * 2, axis=1).astype(np.float32), RATE, subtype="FLOAT")
    by_kind = _by_kind(defect_map.build_defect_map(wav)["events"])
    _assert_raw_readings_in_detector_units(by_kind)
    for kind in ("click", "clip", "dropout"):
        _assert_on_zero_to_one_and_not_clamped(by_kind[kind], kind)
    clicks = sorted(by_kind["click"], key=lambda event: event["severity"])
    assert event_repair.severity_of(clicks[0]) < event_repair.severity_of(clicks[-1])


@pytest.mark.parametrize(
    ("kind", "raw", "expected"),
    [
        ("click", 10.0, 0.0),
        ("click", 100.0, 1.0),
        ("click", 1000.0, 1.0),
        ("click", np.sqrt(1000.0), 0.5),
        ("crackle", 2.0, 0.0),
        ("crackle", 20.0, 1.0),
        ("crackle", 0.0, 0.0),
        ("clip", 0.05, 0.0),
        ("clip", 6.0, 1.0),
        ("dropout", 40.0, 0.5),
        ("dropout", 10.0, 0.0),
        ("hum", 0.25, 0.25),
    ],
)
def test_each_kind_is_placed_on_its_own_scale(kind, raw, expected):
    assert event_repair.severity_of({"type": kind, "severity": raw}) == pytest.approx(expected)


def test_a_mid_click_takes_a_mid_order_and_threshold():
    severity = event_repair.severity_of({"type": "crackle", "severity": np.sqrt(40.0)})
    assert event_repair.BURG_ORDER_MIN < event_repair.burg_order(severity) < event_repair.BURG_ORDER_MAX
    assert event_repair.CRACKLE_THRESHOLD_MIN < event_repair.crackle_threshold(severity) < 7.0
