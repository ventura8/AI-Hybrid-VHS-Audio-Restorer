"""The defect map's 14-20 kHz breathing reader (`defect_pump_fullband`, off).

What has to hold: a floor breathing over the programme's band is found, a steady floor and programme reaching the
band are not, a rate that cannot hold the band reads nothing, and the map asks the reader only with the key on and
the first reader silent, its digest moving only then.
"""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from modules import defect_map
from modules import defect_pump_fullband as fullband
from scripts import realistic_defects as defects

RATE = 44100


def _programme(seconds=12, seed=0):
    """Speech-like bursts under 4 kHz: 0.6 s on, 0.6 s off, each a noise band at a drawn level."""
    rng = np.random.default_rng(seed)
    time = np.arange(seconds * RATE) / RATE
    gate = (np.floor(time / 0.6) % 2 == 0).astype(np.float64)
    tone = sum(np.sin(2 * np.pi * f * time + rng.uniform(0, 6)) for f in (300.0, 700.0, 1500.0, 3000.0))
    return (0.1 * gate * tone).astype(np.float32)


def _hiss(length, seed=1):
    return np.random.default_rng(seed).normal(0.0, 1.0, length).astype(np.float32)


def _breathing(seed=0):
    programme = _programme(seed=seed)
    hiss = _hiss(len(programme), seed + 1)
    level = float(np.sqrt(np.mean(programme.astype(np.float64) ** 2))) / 10.0 ** (15.0 / 20.0)
    floor = hiss / np.std(hiss) * level
    breath = defects.inject_breathing_v2(programme, RATE, _hiss(4 * RATE, seed + 2), np.random.default_rng(seed), 15.0)
    return breath + floor


def _events(mono):
    return fullband.pump_events(mono, RATE, 0, (0, len(mono)), len(mono))


def test_a_breathing_floor_over_the_programme_band_is_found():
    for seed in range(3):
        events = _events(_breathing(seed))
        assert events
        assert {event["type"] for event in events} == {"pump"}
        assert events[0]["meta"]["reader"] == "fullband"


def test_a_steady_floor_is_not():
    programme = _programme()
    hiss = _hiss(len(programme))
    assert not _events(programme + 0.01 * hiss)


def test_programme_reaching_the_band_is_not():
    programme = _programme()
    hiss = _hiss(len(programme))
    assert not _events(programme * (1.0 + 0.3 * hiss) + 0.001 * hiss)


def test_a_rate_without_the_band_reads_nothing():
    mono = _breathing()
    assert not fullband.pump_events(mono, 32000, 0, (0, len(mono)))
    assert not fullband.pump_events(mono[:1000], RATE, 0, (0, 1000))


def test_too_few_frames_or_a_flat_band_give_no_reading():
    assert fullband.reading(np.zeros(500), np.zeros(500)) is None
    programme = np.where(np.arange(500) % 100 < 50, 0.0, 30.0)
    assert fullband.reading(programme, np.zeros(500)) is None
    assert not fullband.breathes(None)


def test_events_outside_the_core_are_left_out():
    mono = _breathing()
    assert not fullband.pump_events(mono, RATE, 0, (len(mono), 2 * len(mono)))
    events = fullband.pump_events(mono, RATE, 0, (0, len(mono)))
    assert all(event["end"] - event["start"] == int(fullband.RECOVERY_S * RATE) for event in events)


def _window(mono):
    return SimpleNamespace(audio=mono[:, None], offset=0, core=(0, len(mono)))


def test_the_map_asks_it_only_with_the_key_on_and_the_first_reader_silent():
    mono = _breathing()
    window = _window(mono)
    first = [{"type": "pump", "meta": {}}]
    with patch.object(defect_map.cfg, "DEFECT_PUMP_FULLBAND", False), patch.object(defect_map.defect_pump, "pump_events", return_value=[]):
        assert not defect_map._pump_events(mono, RATE, window, len(mono))
    with patch.object(defect_map.cfg, "DEFECT_PUMP_FULLBAND", True), patch.object(defect_map.defect_pump, "pump_events", return_value=[]):
        assert defect_map._pump_events(mono, RATE, window, len(mono))
    with (
        patch.object(defect_map.cfg, "DEFECT_PUMP_FULLBAND", True),
        patch.object(defect_map.defect_pump, "pump_events", return_value=first),
    ):
        assert defect_map._pump_events(mono, RATE, window, len(mono)) == first


def test_the_digest_moves_only_with_the_key_on():
    with patch.object(defect_map.cfg, "DEFECT_PUMP_FULLBAND", False):
        off = defect_map.settings_digest()
    with patch.object(defect_map.cfg, "DEFECT_PUMP_FULLBAND", True):
        on = defect_map.settings_digest()
    assert off != on


def test_a_passage_ending_one_frame_before_the_buffer_end_is_kept():
    """`loud_runs` gives an exclusive end: a run ending on the next-to-last frame has an end inside the buffer."""
    loud = np.zeros(400, dtype=bool)
    loud[100:399] = True
    still = np.ones(400, dtype=bool)
    still[:100] = False
    with patch.object(fullband, "frame_classes", side_effect=[(None, loud), (None, still)]):
        ended = fullband._releases(np.zeros(400), 10, 0)
        running = fullband._releases(np.zeros(400), 10, 0)
    assert ended == [399 * 10 + fullband.FFT_SIZE // 2]
    assert running == []
