"""Hum evidence, review round 10 (modules/hum_subtract.py).

Round 9 read the persistence on the 20 s middle of a span only, let a coupling on 2-4 frames refuse a span by
chance, and refused hum under bass music whose 50 Hz rose with the loud passages. The persistence now streams the
whole span, the coupling needs `COUPLING_MIN_FRAMES` frames, and a note must ride the programme on its third
partial too.
"""

import numpy as np
import pytest
import soundfile as sf

from modules import defect_span_apply, hum_subtract

RATE = 16000


def _time(seconds):
    return np.arange(int(seconds * RATE)) / RATE


def _noise(seconds, seed=1):
    return 0.003 * np.random.default_rng(seed).standard_normal(int(seconds * RATE))


def _hum(seconds):
    clock = _time(seconds)
    return sum(0.003 * np.sin(2 * np.pi * 50.0 * k * clock + 0.3 * k) for k in (1, 2, 3))


def _chords(clock, envelope):
    return envelope * sum(0.02 * np.sin(2 * np.pi * hz * clock) for hz in (523.3, 659.3, 784.0))


def _span_reading(tmp_path, audio):
    path = tmp_path / "span.wav"
    sf.write(path, audio, RATE, subtype="FLOAT")
    span = defect_span_apply.Span(0, len(audio), (0,), meta={"mains_hz": 50.0})
    evidence = hum_subtract.file_evidence(path, [span], None)
    with sf.SoundFile(str(path)) as source:
        direct = hum_subtract._span_evidence(source, span, None)
    assert evidence.readings(span) == direct
    return direct.get(0)


def _square_released_late():
    """A square note on 50 Hz held 50 s of a 60 s span, released after the middle 20 s (20-40 s)."""
    clock = _time(60.0)
    held = np.clip((50.0 - clock) / 0.3, 0.0, 1.0)
    square = sum(0.02 / k * np.sin(2 * np.pi * 50.0 * k * clock) for k in (1, 3, 5, 7))
    return held * square + _chords(clock, 1.0) + _noise(60.0)


def test_the_middle_window_alone_takes_the_late_release():
    middle = _square_released_late()[slice(20 * RATE, 40 * RATE)]
    assert hum_subtract.tape_evidence(middle, RATE, 50.0) is not None


def test_a_release_outside_the_middle_window_is_refused(tmp_path):
    assert _span_reading(tmp_path, _square_released_late()) is None


def test_steady_hum_over_a_long_span_is_evidence(tmp_path):
    reading = _span_reading(tmp_path, _hum(60.0) + _noise(60.0))
    assert reading is not None and reading[0] == pytest.approx(50.0, abs=0.01)


def test_persistence_streams_in_blocks(monkeypatch):
    sizes = []
    real = hum_subtract.frame_readings

    def counted(signal, *args):
        sizes.append(len(signal))
        return real(signal, *args)

    monkeypatch.setattr(hum_subtract, "frame_readings", counted)
    assert hum_subtract.persists(_hum(70.0) + _noise(70.0), RATE, 50.0)
    assert max(sizes) == hum_subtract.PERSIST_BLOCK_FRAMES * RATE and sum(sizes) == 70 * RATE


def _short_speech():
    """4 s of hum under voiced speech (110 Hz, vibrato) in two of its four 1 s frames: round 9's coupling read
    r over 0.6 on these four frames by chance and refused it."""
    clock = _time(4.0)
    talking = np.repeat(np.random.default_rng(102).integers(0, 2, 4), RATE).astype(float)
    phase = 2 * np.pi * np.cumsum(110.0 * (1 + 0.1 * np.sin(2 * np.pi * 3 * clock))) / RATE
    speech = 0.05 * talking * sum(np.sin(k * phase) / k for k in range(1, 12))
    return _hum(4.0) + speech + _noise(4.0, 2)


def test_a_short_span_of_hum_under_speech_is_evidence():
    reading = hum_subtract.tape_evidence(_short_speech(), RATE, 50.0)
    assert reading is not None and reading[0] == pytest.approx(50.0, abs=0.01)


def test_coupling_needs_enough_frames():
    broad = np.array([0.01, 0.04] * 4)
    assert not hum_subtract.follows_programme(broad[:7] * 0.5, broad[:7])
    assert hum_subtract.follows_programme(broad * 0.5, broad)


def _bass_music():
    """Hum under music whose kick and bass on 50 Hz rise with the loud passages (4 s phrases)."""
    clock = _time(40.0)
    swell = 0.5 + 0.5 * np.sin(2 * np.pi * clock / 4.0)
    beat = np.exp(-(clock % 0.5) / 0.08)
    low = (0.0012 * swell + 0.0008 * swell * beat) * np.sin(2 * np.pi * 50.0 * clock + 0.3)
    return _hum(40.0) + low + _chords(clock, swell**2) + _noise(40.0), swell


def test_bass_at_the_mains_bin_follows_the_programme_on_the_fundamental():
    audio, _swell = _bass_music()
    frame = RATE
    starts = np.arange(40) * frame
    lines, broadband = hum_subtract.frame_readings(audio, RATE, 50.0, starts, frame)
    assert hum_subtract.follows_programme(lines[0], broadband)
    assert not hum_subtract.follows_programme(lines[1], broadband)


def test_hum_under_bass_music_is_evidence():
    reading = hum_subtract.tape_evidence(_bass_music()[0], RATE, 50.0)
    assert reading is not None and reading[0] == pytest.approx(50.0, abs=0.01)


def test_broadband_leaves_out_the_mains_harmonics():
    clock = _time(2.0)
    starts = np.array([0, RATE])
    lines_only = 0.1 * np.sin(2 * np.pi * 450.0 * clock) + 0.1 * np.sin(2 * np.pi * 1000.0 * clock)
    assert np.all(hum_subtract.broadband_levels(lines_only, RATE, starts, RATE, 50.0) < 1e-4)
    assert np.all(hum_subtract.broadband_levels(lines_only, RATE, starts, RATE) > 1e-3)
