"""Single-signal mapped-event excess (`modules/ear/defect_excess.py`)."""

import numpy as np
import pytest

from modules.ear import defect_excess
from tests.unit.hum_line_audio import RATE, programme

OFFSET_DB = 80.0


def _event(kind, start, end):
    return {"type": kind, "start": int(start), "end": int(end), "channel": None, "severity": 1.0, "meta": {}}


def _tone(seconds=1.0):
    time = np.arange(int(seconds * RATE)) / RATE
    return 0.2 * np.sin(2.0 * np.pi * 220.0 * time)


def test_an_unread_kind_reads_no_excess():
    assert defect_excess.event_excess(_tone(), _event("buzz", 0, 10), RATE, OFFSET_DB) == 0.0


@pytest.mark.parametrize("kind", ["click", "crackle", "clip"])
def test_each_impulse_kind_reads_a_non_negative_excess(kind):
    assert defect_excess.event_excess(_tone(), _event(kind, 2000, 2400), RATE, OFFSET_DB) >= 0.0


def test_a_silent_dropout_reads_a_positive_excess():
    signal = np.ones(RATE)
    signal[2000:2400] = 0.0
    event = _event("dropout", 2000, 2400)
    assert defect_excess.event_excess(signal, event, RATE, OFFSET_DB) > 0.0
    assert defect_excess._dropout_excess(signal, event, RATE) > 0.0


def test_a_short_hum_span_reads_no_line():
    signal = programme(1)
    event = _event("hum", 0, len(signal))
    assert defect_excess.event_excess(signal, event, RATE, OFFSET_DB) == 0.0
    assert defect_excess._hum_excess(signal, event, RATE) == 0.0


def test_a_steady_hum_line_reads_a_positive_excess():
    signal = programme(40, 50.0, -30.0)
    event = _event("hum", 0, len(signal))
    assert defect_excess.event_excess(signal, event, RATE, OFFSET_DB) > 0.0
