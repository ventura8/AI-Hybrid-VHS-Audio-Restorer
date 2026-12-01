"""A mono source's restored track is written as dual-mono stereo at the final mux (`mono_to_stereo`)."""

import numpy as np
import soundfile as sf

from modules import processing


def _wav(path, channels):
    sf.write(str(path), np.zeros((100, channels), dtype=np.float32), 8000)
    return path


def test_a_mono_track_is_panned_after_the_mastering_chain(tmp_path, monkeypatch):
    monkeypatch.setattr(processing, "MONO_TO_STEREO", True)
    mono = _wav(tmp_path / "m.wav", 1)
    assert processing._upmixed("[1:a]loudnorm,alimiter[mastered]", mono) == "[1:a]loudnorm,alimiter,pan=stereo|c0=c0|c1=c0[mastered]"
    assert processing._upmixed(None, mono) == "[1:a]pan=stereo|c0=c0|c1=c0[mastered]"


def test_a_stereo_track_an_unreadable_one_and_the_switch_keep_the_graph(tmp_path, monkeypatch):
    monkeypatch.setattr(processing, "MONO_TO_STEREO", True)
    assert processing._upmixed("[1:a]x[mastered]", _wav(tmp_path / "s.wav", 2)) == "[1:a]x[mastered]"
    assert processing._upmixed(None, tmp_path / "absent.wav") is None
    monkeypatch.setattr(processing, "MONO_TO_STEREO", False)
    assert processing._upmixed(None, _wav(tmp_path / "m.wav", 1)) is None
