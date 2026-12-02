"""A mono source's restored track is written as dual-mono stereo at the final mux (`mono_to_stereo`)."""

import numpy as np
import soundfile as sf

from modules import processing

PAN = "pan=stereo|c0=c0|c1=c0"


def _wav(path, channels):
    sf.write(str(path), np.zeros((100, channels), dtype=np.float32), 8000)
    return path


def test_a_mono_track_is_panned_before_the_mastering_chain():
    assert processing._upmixed("[1:a]loudnorm,alimiter[mastered]", True) == f"[1:a]{PAN},loudnorm,alimiter[mastered]"
    assert processing._upmixed(None, True) == f"[1:a]{PAN}[mastered]"


def test_only_a_readable_mono_track_is_upmixed(tmp_path, monkeypatch):
    monkeypatch.setattr(processing, "MONO_TO_STEREO", True)
    assert processing._upmix_wanted(_wav(tmp_path / "m.wav", 1))
    assert not processing._upmix_wanted(_wav(tmp_path / "s.wav", 2))
    assert not processing._upmix_wanted(tmp_path / "absent.wav")


def test_the_switch_and_a_stereo_track_keep_the_graph(tmp_path, monkeypatch):
    assert processing._upmixed("[1:a]x[mastered]", False) == "[1:a]x[mastered]"
    monkeypatch.setattr(processing, "MONO_TO_STEREO", False)
    assert not processing._upmix_wanted(_wav(tmp_path / "m2.wav", 1))


def test_loudnorm_measures_the_panned_track_and_stereo_keeps_its_call(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(processing, "_resolve_single_track_loudnorm_args", lambda *a, **k: calls.append(k) or None)
    processing._single_track_loudnorm("v.mp4", "m.wav", 3.0, 48000, True)
    processing._single_track_loudnorm("v.mp4", "s.wav", 3.0, 48000, False)
    assert calls[0]["graph_prefix"] == f"[1:a]{PAN},"
    assert calls[1] == {"total_duration": 3.0, "sample_rate": 48000}


def test_the_measurement_graph_starts_with_the_pan(monkeypatch):
    from modules import mastering

    seen = []
    monkeypatch.setattr(mastering, "_resolve_measured_loudnorm", lambda inputs, prefix, **_k: seen.append(prefix))
    mastering._resolve_single_track_loudnorm_args("v.mp4", "m.wav", graph_prefix=f"[1:a]{PAN},")
    mastering._resolve_single_track_loudnorm_args("v.mp4", "s.wav")
    assert seen == [f"[1:a]{PAN},", "[1:a]"]
