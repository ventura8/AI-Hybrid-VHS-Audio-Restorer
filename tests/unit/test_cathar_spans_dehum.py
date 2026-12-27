"""dehum confined to the hum events runs on the whole file and splices only the events (`modules/cathar_spans.py`)."""

import os
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from modules import cathar_spans
from modules.utils import CATHAR_BIN

RATE = 44100


def _map(*events):
    return {"version": 1, "sample_rate": RATE, "source_sha": "x", "events": list(events)}


def _hum_event(start, end, channel=None):
    return {"type": "hum", "start": start, "end": end, "channel": channel, "severity": 1.0, "meta": {}}


def _hum_source(tmp_path, seconds=6):
    """Drifting 50 Hz hum and seven harmonics under noise, stereo."""
    rng = np.random.default_rng(5)
    t = np.arange(seconds * RATE) / RATE
    phase = 2 * np.pi * np.cumsum(50.0 * (1 + 0.004 * np.sin(2 * np.pi * 0.07 * t))) / RATE
    hum = sum(0.03 / k * np.sin(k * phase + k) for k in range(1, 9))
    audio = (hum[:, None] + 0.02 * rng.standard_normal((len(t), 2))).astype(np.float32)
    path = tmp_path / "in.wav"
    sf.write(str(path), audio, RATE, subtype="FLOAT")
    return path, audio


def test_dehum_cuts_the_whole_file():
    """dehum has no margin: its chunk is the file."""
    assert cathar_spans.cut_bounds((3 * RATE, 4 * RATE), 10 * RATE, RATE, "dehum") == (0, 10 * RATE)


def test_dehum_runs_once_on_the_whole_input_and_splices_the_events(tmp_path, monkeypatch):
    """One cathar run on the input; only the events' samples and channels come from it."""
    monkeypatch.setattr(cathar_spans.config, "CATHAR_ENABLE_AZIMUTH", False)
    source, audio = _hum_source(tmp_path, seconds=2)
    calls = []

    def run(cmd, description=None):
        calls.append((cmd, description))
        sf.write(cmd[cmd.index("-o") + 1], audio + 1.0, RATE, subtype="FLOAT")

    events = _map(_hum_event(100, 200, channel=1), _hum_event(RATE, RATE + 50))
    with cathar_spans.active(events), patch.object(cathar_spans, "run_command_with_progress", side_effect=run):
        cathar_spans.run_on_events("dehum", ["dehum", "--freq", "50", cathar_spans.EVENTS_TAG + "ab"], source, tmp_path / "o.wav", "d")
    out = sf.read(str(tmp_path / "o.wav"), dtype="float32", always_2d=True)[0]
    expected = audio.copy()
    expected[100:200, 1] += 1.0
    second = slice(RATE, RATE + 50)
    expected[second] += 1.0
    assert np.array_equal(out, expected)
    assert len(calls) == 1
    assert calls[0][0][1:4] == ["dehum", "--freq", "50"]
    assert calls[0][0][4] == str(source)
    assert not (tmp_path / "o.whole_out.wav").exists()


@pytest.mark.skipif(not (CATHAR_BIN and os.path.exists(str(CATHAR_BIN))), reason="cathar not installed")
def test_real_cathar_dehum_events_equal_the_whole_file_run(tmp_path, monkeypatch):
    """cathar 0.8.0: inside the event bit for bit the whole-file run, outside the input."""
    monkeypatch.setattr(cathar_spans.config, "CATHAR_ENABLE_AZIMUTH", False)
    source, audio = _hum_source(tmp_path)
    args = ["dehum", "--freq", "50", "--harmonics", "8", "--adaptive"]
    cathar_spans.run_command_with_progress([CATHAR_BIN] + args + [str(source), "-o", str(tmp_path / "w.wav"), "--no-banner"])
    whole = sf.read(str(tmp_path / "w.wav"), dtype="float32", always_2d=True)[0]
    assert not np.array_equal(whole, audio)
    with cathar_spans.active(_map(_hum_event(2 * RATE, 3 * RATE))):
        cathar_spans.run_on_events("dehum", args, source, tmp_path / "e.wav", "d")
    event = sf.read(str(tmp_path / "e.wav"), dtype="float32", always_2d=True)[0]
    inside = slice(2 * RATE, 3 * RATE)
    assert np.array_equal(event[inside], whole[inside])
    event[inside] = audio[inside]
    assert np.array_equal(event, audio)
