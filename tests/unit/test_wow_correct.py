"""Wow and flutter correction against the recorded line whine (`modules/wow_correct.py`, `two_pass_wow_correct`)."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import butter, hilbert, sosfiltfilt

from modules import two_pass, wow_correct
from modules.vhs_segments import Scene

RATE = 48000
SECONDS = 12.0
WHINE_HZ = 15734.26
TONE_HZ = 2500.0
WOW = (0.003, 1.0)
FLUTTER = (0.001, 10.0)


def _material_time(times):
    """Recorded time at each playback time under 0.3 % wow at 1 Hz and 0.1 % flutter at 10 Hz (speed = d tau / dt)."""
    tau = np.array(times, dtype=np.float64)
    for depth, hz in (WOW, FLUTTER):
        tau -= depth / (2.0 * math.pi * hz) * np.cos(2.0 * math.pi * hz * times)
    return tau


def _speech(tau):
    """A voiced, syllabic speech-like signal: 140 Hz +- 30 Hz glide, harmonics rolling off, a 4 Hz envelope."""
    phase = 2.0 * math.pi * (140.0 * tau - 30.0 / (2.0 * math.pi * 0.7) * np.cos(2.0 * math.pi * 0.7 * tau))
    voice = sum(np.sin(k * phase) * 0.08 / k for k in range(1, 30))
    return voice * 0.5 * (1.0 + np.sin(2.0 * math.pi * 4.0 * tau))


def _tape(steady_whine=False, seconds=SECONDS, seed=1):
    times = np.arange(int(seconds * RATE)) / RATE
    tau = _material_time(times)
    whine_time = times if steady_whine else tau
    rng = np.random.default_rng(seed)
    mono = 0.2 * np.sin(2.0 * math.pi * TONE_HZ * tau) + _speech(tau) + 0.01 * np.sin(2.0 * math.pi * WHINE_HZ * whine_time)
    return mono + 0.002 * rng.standard_normal(len(times))


def _tone_drift(mono):
    """The programme tone's relative frequency deviation (RMS) over 10 ms blocks, edges trimmed."""
    sos = butter(4, (TONE_HZ - 150.0, TONE_HZ + 150.0), btype="band", fs=RATE, output="sos")
    phase = np.unwrap(np.angle(hilbert(sosfiltfilt(sos, mono))))
    block = RATE // 100
    per_block = np.diff(phase[::block]) * 100.0 / (2.0 * math.pi)
    trimmed = per_block[50:-50]
    return float(np.std(trimmed / np.mean(trimmed)))


def test_wow_and_flutter_are_reduced_tenfold():
    mono = _tape()
    positions = wow_correct.warp_positions(mono, RATE)
    assert positions is not None
    corrected = wow_correct.variable_resample(mono[:, None], positions)[:, 0]
    before, after = _tone_drift(mono), _tone_drift(corrected)
    assert before > 0.002
    assert after * 10.0 <= before


def test_a_steady_whine_under_a_drifting_programme_is_refused():
    mono = _tape(steady_whine=True)
    track = wow_correct.track_whine(mono, RATE)
    assert track is not None
    assert "steady" in wow_correct.refusal(track, mono, RATE)
    assert wow_correct.warp_positions(mono, RATE) is None


def test_a_whine_the_programme_does_not_follow_is_refused():
    """A wowing whine over a programme held steady: the correlation test refuses it."""
    times = np.arange(int(SECONDS * RATE)) / RATE
    mono = 0.2 * np.sin(2.0 * math.pi * TONE_HZ * times) + 0.01 * np.sin(2.0 * math.pi * WHINE_HZ * _material_time(times))
    track = wow_correct.track_whine(mono, RATE)
    assert "does not follow" in wow_correct.refusal(track, mono, RATE)


def test_no_whine_and_low_rates_are_left_alone():
    rng = np.random.default_rng(3)
    noise = 0.01 * rng.standard_normal(RATE * 4)
    assert wow_correct.track_whine(noise, RATE) is None
    assert wow_correct.track_whine(noise, 22050) is None
    assert wow_correct.warp_positions(noise, RATE) is None


def test_a_programme_without_held_partials_cannot_confirm_the_whine():
    times = np.arange(int(SECONDS * RATE)) / RATE
    tau = _material_time(times)
    rng = np.random.default_rng(4)
    mono = 0.05 * rng.standard_normal(len(times)) + 0.05 * np.sin(2.0 * math.pi * WHINE_HZ * tau)
    track = wow_correct.track_whine(mono, RATE)
    assert "held partials" in wow_correct.refusal(track, mono, RATE)


def _write(path, data):
    sf.write(str(path), np.asarray(data, dtype=np.float32), RATE, subtype="FLOAT")
    return path


def test_each_scene_keeps_its_length(tmp_path):
    """Corrected and refused scenes, and a gap between them, keep their sample counts; a refused scene its samples."""
    tape = _tape(seconds=8.0)
    quiet = 0.01 * np.random.default_rng(5).standard_normal(RATE * 2)
    stereo = np.stack([np.concatenate([tape, quiet, tape]), np.concatenate([tape, quiet, tape]) * 0.5], axis=1)
    source = _write(tmp_path / "original.wav", stereo)
    first, gap = len(tape), len(quiet)
    bounds = [(first + gap, 2 * first + gap), (0, first)]
    target = wow_correct.correct_file(source, tmp_path / "out.wav", bounds)
    out, rate = sf.read(str(target), dtype="float32", always_2d=True)
    assert rate == RATE
    assert out.shape == stereo.shape
    between = slice(first, first + gap)
    np.testing.assert_array_equal(out[between], stereo[between].astype(np.float32))
    assert not np.array_equal(out[:first], stereo[:first].astype(np.float32))


def test_the_time_map_ends_where_the_scene_does():
    speed = 1.0 + 0.003 * np.sin(np.linspace(0.0, 20.0, 600))
    positions = wow_correct.time_map(speed / speed.mean(), 32, 19000)
    assert len(positions) == 19000
    assert positions[0] == 0.0
    assert abs(positions[-1] - 18999) < 1.0
    assert np.all(np.diff(positions) > 0)


def test_the_resampler_is_transparent_at_unit_speed():
    """Programme under 0.8 of Nyquist passes the 0.97 cutoff unchanged."""
    rng = np.random.default_rng(6)
    data = sosfiltfilt(butter(12, 0.8, output="sos"), rng.standard_normal((4000, 2)), axis=0)
    out = wow_correct.variable_resample(data, np.arange(4000, dtype=np.float64))
    np.testing.assert_allclose(out[100:-100], data[100:-100], atol=2e-3 * np.std(data))


def test_the_resampler_reads_between_samples():
    """A half-sample shift of a band-limited tone matches the tone's own value there."""
    times = np.arange(8000)
    data = np.sin(2.0 * math.pi * 0.05 * times)[:, None]
    out = wow_correct.variable_resample(data, times[100:7900] + 0.5)
    expected = np.sin(2.0 * math.pi * 0.05 * (times[100:7900] + 0.5))
    np.testing.assert_allclose(out[:, 0], expected, atol=1e-4)


def test_a_lost_lock_ramps_to_the_local_median():
    rate = 1500.0
    freq = np.full(6000, 15734.0) + 5.0 * np.sin(np.arange(6000) / 50.0)
    locked = np.ones(6000, dtype=bool)
    locked[2500:3500] = False
    freq[2500:3500] = 16000.0
    speed = wow_correct.held_speed(freq, locked, rate)
    assert np.max(np.abs(speed[2500:3500] - 1.0)) < 0.001
    assert wow_correct.held_speed(freq, np.zeros(6000, dtype=bool), rate).tolist() == [1.0] * 6000


def test_a_mostly_unlocked_track_is_refused():
    track = SimpleNamespace(locked_share=0.2, wow=0.003)
    assert "locked on 20 %" in wow_correct.refusal(track, None, RATE)


def test_held_runs_need_enough_frames():
    assert not wow_correct.held_runs(np.array([100.0]))
    assert not wow_correct.held_runs(np.array([100.0, 150.0, 100.0, 150.0]))
    assert [run.tolist() for run in wow_correct.held_runs(np.full(8, 200.0))] == [list(range(8))]


def test_agreement_without_reference_motion_refuses():
    assert "does not follow" in wow_correct._agreement(np.zeros(4), np.zeros(4))


def test_the_key_off_returns_the_source_itself(monkeypatch, tmp_path):
    monkeypatch.setattr(wow_correct.cfg, "TWO_PASS_WOW_CORRECT", False)
    original = tmp_path / "original.wav"
    assert wow_correct.apply(original, tmp_path, SimpleNamespace(scenes=[])) is original
    assert not (tmp_path / "two_pass").exists()


def test_the_key_on_writes_the_corrected_source(monkeypatch, tmp_path):
    monkeypatch.setattr(wow_correct.cfg, "TWO_PASS_WOW_CORRECT", True)
    source = _write(tmp_path / "original.wav", _tape(seconds=6.0))
    scene = Scene(0, RATE * 6, "recording")
    corrected = wow_correct.apply(source, tmp_path, SimpleNamespace(scenes=[scene]))
    assert corrected == tmp_path / "two_pass" / "original_wow.wav"
    assert sf.info(str(corrected)).frames == RATE * 6


def _corrected_with_a_time_map(_source, target, _bounds):
    """A correction that warped a scene: its time map lies beside the corrected file."""
    (target.parent / wow_correct.WARP_NAME).write_bytes(b"warp")
    return target


@pytest.mark.parametrize("enabled", [False, True])
def test_two_pass_reads_the_corrected_source_only_with_the_key(monkeypatch, tmp_path, enabled):
    """Off, every step after pass 1 reads `original_wav` itself (the single path, byte for byte)."""
    monkeypatch.setattr(wow_correct.cfg, "TWO_PASS_WOW_CORRECT", enabled)
    scenes = [Scene(0, RATE, "recording"), Scene(RATE, 2 * RATE, "recording")]
    monkeypatch.setattr(two_pass, "_segmentation", lambda _o, _w: SimpleNamespace(scenes=scenes, events=[], rate=RATE))
    monkeypatch.setattr(wow_correct, "correct_file", _corrected_with_a_time_map)
    seen = []
    monkeypatch.setattr(two_pass, "_tape_scan", lambda _m, original: seen.append(original) or ("vhs_native", None))
    assert two_pass.run("vhs_native", tmp_path, tmp_path / "original.wav", "v.mp4", "o.mp4", 2.0) is False
    expected = tmp_path / "two_pass" / "original_wow.wav" if enabled else tmp_path / "original.wav"
    assert seen == [expected]


def test_the_line_rates_are_the_broadcast_standards():
    """PAL 15625 Hz and NTSC 15734.26 Hz (VERIFIED.md), not the rounded 15734."""
    assert wow_correct.LINE_RATES_HZ == (15625.0, 15734.26)


def test_the_steady_floor_sits_well_under_linear_track_wow():
    """A deck's linear-track W&F is 0.2-0.4 % WRMS (VERIFIED.md): the steady floor stays a tenth of the lowest."""
    assert wow_correct.MIN_WOW <= 0.002 / 10.0
