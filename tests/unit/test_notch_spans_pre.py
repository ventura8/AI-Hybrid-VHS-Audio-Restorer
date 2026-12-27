"""`two_pass_notch_spans` on the pre-conditioning graph (modules/notch_spans_pre.py): mains and CRT notches gated."""

import shutil
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from modules import config as cfg
from modules import filters, notch_spans, notch_spans_pre, processing, utils

RATE = 44100
SECONDS = 8
HALF = RATE * SECONDS // 2
CONFIG = {"highpass_hz": 40, "enable_adeclick": True, "notch_hz": 50.0, "crt_notch_hz": 15625.0, "resonance_hz": 2400.0}

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which(utils.FFMPEG_BIN) or Path(utils.FFMPEG_BIN).is_file()), reason="needs the ffmpeg binary"
)


def _strategy(events):
    return {notch_spans.MAP_KEY: {"version": 2, "sample_rate": RATE, "events": events}}


def _line(audio, low, high, freq):
    """The `freq` line's power over samples [low, high) of channel 0, read by projection."""
    times = np.arange(low, high) / RATE
    return float(np.abs(np.sum(audio[low:high, 0] * np.exp(-2j * np.pi * freq * times))) ** 2) / (high - low) ** 2


@pytest.fixture(name="source")
def _source(tmp_path):
    """Programme noise with 50 Hz hum in its first half and a 15625 Hz whistle in its second."""
    times = np.arange(RATE * SECONDS) / RATE
    programme = 0.05 * np.random.default_rng(3).standard_normal(RATE * SECONDS)
    hum = np.where(times < SECONDS / 2, 0.2 * np.sin(2 * np.pi * 50.0 * times), 0.0)
    whistle = np.where(times >= SECONDS / 2, 0.05 * np.sin(2 * np.pi * 15625.0 * times), 0.0)
    path = tmp_path / "source.wav"
    sf.write(str(path), np.column_stack([programme + hum + whistle] * 2).astype(np.float32), RATE, subtype="FLOAT")
    return path


def _read(path):
    return sf.read(str(path), dtype="float32", always_2d=True)[0]


def test_the_clean_graph_and_the_notches_make_the_whole_graph():
    """The clean graph is the whole graph without its mains and CRT notches, the resonance kept; the parts in order."""
    whole = filters._precondition_filter_from_config(CONFIG)
    clean = filters._precondition_filter_from_config(notch_spans_pre.clean_config(CONFIG))
    parts = notch_spans_pre.gated_filters(CONFIG)
    assert [kind for kind, _ in parts] == ["hum", "whistle"]
    assert "w=12" in clean
    assert "f=50" not in clean
    assert "f=15625" not in clean
    notches = ",".join(graph for _, graph in parts)
    prefix, resonance = clean.rsplit(",", 1)
    assert whole == f"{prefix},{notches},{resonance}"


def test_a_measured_centre_and_its_kept_nominal_are_both_gated():
    """Both mains pairs move into the hum part; none stays in the clean graph."""
    measured = {**CONFIG, "notch_centre_hz": 49.7, "notch_keep_nominal": True}
    hum = dict(notch_spans_pre.gated_filters(measured))["hum"]
    assert "f=49.7" in hum
    assert "f=50.0" in hum
    assert "f=49.7" not in filters._precondition_filter_from_config(notch_spans_pre.clean_config(measured))
    assert notch_spans_pre.gated_filters({"notch_hz": 0.0}) == []


def test_off_the_graph_is_todays(monkeypatch, tmp_path):
    """Key off (or no map): today's call, the same arguments, the same file."""
    monkeypatch.setattr(cfg, "TWO_PASS_NOTCH_SPANS", False)
    calls = []
    monkeypatch.setattr(processing, "_filter_precondition_step", lambda *a, **k: calls.append((a, k)) or a[1])
    strategy = {"precondition_filters": CONFIG, **_strategy([])}
    out, _ = processing._resolve_preconditioned_audio(tmp_path, tmp_path / "in.wav", 8.0, "auto_pure_linear", strategy)
    assert calls
    assert calls[0][0][2] == CONFIG
    assert out == calls[0][0][1]
    monkeypatch.setattr(notch_spans_pre, "_filter_precondition_step", lambda *a, **k: a[1])
    assert notch_spans_pre.precondition("in.wav", "out.wav", CONFIG, strategy) == "out.wav"


def test_on_the_resolver_hands_the_graph_to_the_gated_form(monkeypatch, tmp_path):
    """Key on with a map: the resolver takes the gated pre-conditioning."""
    monkeypatch.setattr(cfg, "TWO_PASS_NOTCH_SPANS", True)
    monkeypatch.setattr(processing._notch_spans_pre, "precondition", lambda *a, **k: "gated.wav")
    strategy = {"precondition_filters": CONFIG, **_strategy([])}
    assert processing._resolve_preconditioned_audio(tmp_path, tmp_path / "in.wav", 8.0, "auto", strategy)[0] == "gated.wav"


@needs_ffmpeg
def test_each_notch_runs_in_its_own_tone(monkeypatch, source, tmp_path):
    """Hum notched in the first half, whistle in the second, in one modest extra pass each."""
    monkeypatch.setattr(cfg, "TWO_PASS_NOTCH_SPANS", True)
    events = [{"type": "hum", "start": 0, "end": HALF, "severity": 6.0}, {"type": "whistle", "start": HALF, "end": 2 * HALF}]
    started = time.perf_counter()
    gated = _read(notch_spans_pre.precondition(source, tmp_path / "pre.wav", CONFIG, _strategy(events)))
    elapsed = time.perf_counter() - started
    reference = tmp_path / "reference"
    reference.mkdir()
    clean = _read(filters._filter_precondition_step(source, reference / "clean.wav", notch_spans_pre.clean_config(CONFIG)))
    assert gated.shape == clean.shape
    assert _line(gated, RATE, HALF - RATE, 50.0) < 1e-3 * _line(clean, RATE, HALF - RATE, 50.0)
    assert _line(gated, HALF + RATE, 2 * HALF - RATE, 15625.0) < 1e-2 * _line(clean, HALF + RATE, 2 * HALF - RATE, 15625.0)
    assert elapsed < 60.0


@needs_ffmpeg
def test_a_hum_span_keeps_the_rest_bit_identical_to_the_clean_graph(monkeypatch, source, tmp_path):
    """One hum span: past its margin and ramp the output is the clean graph's to the bit (the whistle has no span)."""
    monkeypatch.setattr(cfg, "TWO_PASS_NOTCH_SPANS", True)
    gated = _read(notch_spans_pre.precondition(source, tmp_path / "pre.wav", CONFIG, _strategy([{"type": "hum", "start": 0, "end": HALF}])))
    reference = tmp_path / "reference"
    reference.mkdir()
    clean = _read(filters._filter_precondition_step(source, reference / "clean.wav", notch_spans_pre.clean_config(CONFIG)))
    edge = HALF + int((notch_spans.MARGIN_S + notch_spans.RAMP_S) * RATE)
    assert np.array_equal(gated[edge:], clean[edge:])
    assert not np.array_equal(gated[:HALF], clean[:HALF])
