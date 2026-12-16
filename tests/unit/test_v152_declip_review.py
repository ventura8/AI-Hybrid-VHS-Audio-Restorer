"""Opt-in declip decisions and threshold protections from the v1.5.2 review."""

import errno
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from modules import (
    analog_clip,
    auto_scanner,
    cathar,
    cathar_declip_split,
    cathar_spans,
    config,
    declip_first,
    declip_threshold,
    process_start,
)
from tests.unit import cathar_repair_apl_audio as shared


@pytest.mark.parametrize("probe", ["channel_count", "needs_chunks", "whole_file_reserved"])
@pytest.mark.parametrize("commit", [False, True])
def test_split_metadata_propagates_resource_errors(monkeypatch, probe, commit):
    error = OSError(errno.ENOMEM, "")
    if commit:
        error = OSError("commit exhausted")
        error.winerror = process_start.COMMITMENT_LIMIT
    monkeypatch.setattr(process_start, "_file", [])
    monkeypatch.setattr(sf, "info", Mock(side_effect=error))
    args = (Mock(), "source") if probe == "whole_file_reserved" else ("source",)
    with pytest.raises(OSError) as caught:
        getattr(cathar_declip_split, probe)(*args)
    assert caught.value is error
    assert bool(process_start._file) is commit


def test_clip_event_cannot_enable_a_disabled_stage(monkeypatch):
    monkeypatch.setattr(cathar, "CATHAR_ENABLE_DECLIP", False)
    monkeypatch.setattr(cathar, "CATHAR_DECLIP_MODE", "detected")
    monkeypatch.setattr(config, "TWO_PASS_DEFECT_REPAIR", True)
    events = shared.defect_map(shared.event("clip", 100, 120))
    with cathar_spans.active(events):
        assert cathar_spans.mode("declip") == cathar_spans.EVENTS
        assert not cathar._declip_now({})
    assert not declip_first._cathar_declips({"defect_map": events})


def test_fixed_fallback_must_clear_the_peak_as_float32():
    peak = np.float32(0.95)
    threshold = declip_threshold.channel_threshold(((float(peak), []), (0.4, [])), 0.95)
    assert np.float32(threshold) > peak


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan])
def test_nonfinite_sample_does_not_hide_the_other_channels_plateau(tmp_path, bad):
    source = tmp_path / "nonfinite.wav"
    clean = np.tile([0.1, 0.7, 0.7, 0.7, 0.2], 5)
    other = np.zeros_like(clean)
    other[4] = bad
    sf.write(source, np.column_stack((other, clean)), 8000, subtype="FLOAT")
    assert declip_threshold.channel_thresholds(source) == [config.CATHAR_DECLIP_THRESHOLD, pytest.approx(0.7, abs=1e-6)]


def test_unsteady_single_bin_rails_fall_back_to_count(monkeypatch):
    monkeypatch.setattr(config, "DECLIP_VERDICT", "analog")
    rng = np.random.default_rng(42)
    rows = np.zeros((32, 1024))
    for index, row in enumerate(rows):
        pairs = 128 if index % 2 else 384
        row[:pairs], row[slice(pairs, 2 * pairs)] = 1.0, -1.0
        rng.shuffle(row)
    signal = rows.ravel()
    assert not analog_clip.coder_lowpass(signal, 48000)
    assert auto_scanner._clipping_verdicts(signal, 48000, None) == (True, True, {"clipping_verdict": "count"})


def test_quoted_false_keeps_confined_declip_off(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text('cathar_declip_confined: "false"\n', encoding="utf-8")
    monkeypatch.setattr(config, "_find_config_path", lambda: path)
    assert config.load_config()[0]["cathar_declip_confined"] is False
