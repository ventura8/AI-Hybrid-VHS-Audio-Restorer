"""The planned hiss gain on inverted, DC-offset and pause-free tapes, and at the tape's end."""

import numpy as np
import pytest
import soundfile as sf

from modules import planned_hiss, planned_hiss_gain
from tests.unit.planned_audio import RATE, band_db, speech_hf


def test_inverted_stereo_keeps_hf_programme_in_planned_hiss(tmp_path):
    seconds = 24
    rng = np.random.default_rng(11)
    prog = speech_hf(seconds)
    hiss = rng.standard_normal((seconds * RATE, 2)) * 0.01
    source_audio = np.column_stack((prog, -0.95 * prog)).astype(np.float32) + hiss.astype(np.float32)
    safe_audio = np.column_stack((prog, -0.95 * prog)).astype(np.float32) + (0.25 * hiss).astype(np.float32)
    source, safe = tmp_path / "source.wav", tmp_path / "safe.wav"
    sf.write(source, source_audio, RATE, subtype="FLOAT")
    sf.write(safe, safe_audio, RATE, subtype="FLOAT")
    found = planned_hiss.render(source, safe, tmp_path / "out", ("planned_hiss_deep",))
    deep = sf.read(found["planned_hiss_deep"], dtype="float32")[0]
    phrase = (10 * RATE, 13 * RATE)
    pause = (int(13.5 * RATE), int(14.5 * RATE))
    assert band_db(deep, phrase, (3000.0, 5600.0)) > band_db(safe_audio, phrase, (3000.0, 5600.0)) - 1.0
    assert band_db(deep, pause, (5000.0, 12000.0)) < band_db(safe_audio, pause, (5000.0, 12000.0)) - 3.0


def test_pause_free_scene_gets_no_cut_at_all(tmp_path):
    seconds = 10
    time = np.arange(seconds * RATE) / RATE
    music = sum(np.sin(2 * np.pi * hz * time) for hz in (220.0, 440.0, 660.0, 3500.0)) * 0.05
    hiss = np.random.default_rng(13).standard_normal((seconds * RATE, 2)) * 0.002
    audio = music[:, None].astype(np.float32) + hiss.astype(np.float32)
    source, safe = tmp_path / "source.wav", tmp_path / "safe.wav"
    sf.write(source, audio, RATE, subtype="FLOAT")
    sf.write(safe, audio, RATE, subtype="FLOAT")
    found = planned_hiss.render(source, safe, tmp_path / "out", ("planned_hiss_deep",))
    deep = sf.read(found["planned_hiss_deep"], dtype="float32")[0]
    np.testing.assert_array_equal(deep, audio)


def test_dc_offset_on_source_still_detects_pauses(tmp_path):
    seconds = 24
    hiss = np.random.default_rng(17).standard_normal((seconds * RATE, 2)) * 0.01
    voice = speech_hf(seconds)[:, None]
    source_audio = (voice + hiss + 0.49).astype(np.float32)
    safe_audio = (voice + 0.25 * hiss).astype(np.float32)
    source, safe = tmp_path / "source.wav", tmp_path / "safe.wav"
    sf.write(source, source_audio, RATE, subtype="FLOAT")
    sf.write(safe, safe_audio, RATE, subtype="FLOAT")
    found = planned_hiss.render(source, safe, tmp_path / "out", ("planned_hiss_deep",))
    deep = sf.read(found["planned_hiss_deep"], dtype="float32")[0]
    pause = (int(13.5 * RATE), int(14.5 * RATE))
    assert band_db(deep, pause, (5000.0, 12000.0)) < band_db(safe_audio, pause, (5000.0, 12000.0)) - 6.0


def test_last_partial_analysis_row_keeps_its_scenes_depth():
    count = 10 * RATE + 3528
    held = (RATE, ((0, 10 * RATE),))
    spans = planned_hiss._spans(held, RATE, count)
    total = planned_hiss.frame_count(count)
    assert spans[-1][1] == total
    freqs = np.fft.rfftfreq(planned_hiss.FRAME, 1 / RATE)
    scene = planned_hiss_gain.Scene(0, spans[-1][1], np.ones_like(freqs), np.full_like(freqs, 18.0, dtype=np.float32))
    tape = planned_hiss_gain.Tape(freqs, np.ones(total, dtype=bool), (scene,), None, 1.0)
    zeros = np.zeros((total, len(freqs)), dtype=np.float32)
    block = planned_hiss_gain.Cells(0, zeros, zeros, np.ones_like(zeros))
    depth = planned_hiss_gain._depth(tape, block, planned_hiss_gain.Strength(24.0, None))
    assert float(depth[-1, -1]) == pytest.approx(20.0, abs=0.05)
