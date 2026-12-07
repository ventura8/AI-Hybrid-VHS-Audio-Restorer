"""Direct behavioural tests of modules/hum_subtract.py on synthetic signals."""

import numpy as np
import pytest
import soundfile as sf

from modules import defect_span_apply, hum_subtract

RATE = 16000
SECONDS = 6.0


def _time(seconds=SECONDS):
    return np.arange(int(seconds * RATE)) / RATE


def _speech_like(seed=1, seconds=SECONDS):
    """Noise shaped into syllables: a 4 Hz on/off envelope over band-limited noise, no steady lines."""
    rng = np.random.default_rng(seed)
    noise = np.convolve(rng.standard_normal(int(seconds * RATE)), np.hanning(9), mode="same")
    envelope = np.clip(np.sin(2 * np.pi * 4.0 * _time(seconds)), 0.0, None)
    return 0.05 * noise * envelope


def _drifting_hum(mains=50.0, drift=0.3, seconds=SECONDS, harmonics=(1, 2, 3, 5)):
    """A hum whose fundamental wanders by `drift` Hz over a 0.2 Hz cycle, with odd and even harmonics."""
    time = _time(seconds)
    frequency = mains + drift * np.sin(2 * np.pi * 0.2 * time)
    phase = 2 * np.pi * np.cumsum(frequency) / RATE
    return sum(0.05 / k * np.cos(k * phase + 0.3 * k) for k in harmonics)


def _line_db(signal, hz):
    """The level of the strongest bin within 2 Hz of `hz` in a Hann-windowed spectrum."""
    spectrum = np.abs(np.fft.rfft(signal * np.hanning(len(signal))))
    freqs = np.fft.rfftfreq(len(signal), 1.0 / RATE)
    return 20 * np.log10(np.max(spectrum[np.abs(freqs - hz) <= 2.0]) + 1e-12)


def _rms_db(signal, reference):
    return 20 * np.log10(np.sqrt(np.mean(signal**2)) / np.sqrt(np.mean(reference**2)) + 1e-12)


@pytest.mark.parametrize("mains", [50.0, 60.0])
def test_each_harmonic_of_a_drifting_hum_comes_down(mains):
    hum, speech = _drifting_hum(mains), _speech_like()
    mixed = hum + speech
    cleaned = mixed - hum_subtract.estimate_hum(mixed, RATE)
    # The 5th harmonic drifts five times as far (1.5 Hz) and sits 14 dB under the fundamental, nearer the speech.
    for harmonic, floor_db in ((1, 20.0), (2, 20.0), (3, 20.0), (5, 12.0)):
        drop = _line_db(hum, harmonic * mains) - _line_db(cleaned - speech, harmonic * mains)
        assert drop > floor_db, (harmonic, drop)


def test_the_family_is_read_from_the_signal_when_none_is_given():
    mixed = _drifting_hum(60.0) + _speech_like()
    planned = hum_subtract.plan(mixed, RATE)
    assert planned is not None
    assert abs(planned[0] - 60.0) <= hum_subtract.REFINE_HZ
    assert {1.0, 2.0, 3.0, 5.0} <= set(planned[1].tolist())


def test_the_speech_survives_the_subtraction():
    hum, speech = _drifting_hum(), _speech_like()
    residual = hum + speech - hum_subtract.estimate_hum(hum + speech, RATE) - speech
    assert _rms_db(residual, speech) < -20.0


def test_clean_speech_carries_no_hum_and_is_left_alone():
    speech = _speech_like()
    assert hum_subtract.estimate_hum(speech, RATE) is None
    assert hum_subtract.plan(speech, RATE) is None


def test_silence_and_a_span_shorter_than_one_frame_are_left_alone():
    assert hum_subtract.estimate_hum(np.zeros(int(SECONDS * RATE)), RATE) is None
    short = _drifting_hum()[: int(hum_subtract.FRAME_S * RATE) - 1]
    assert hum_subtract.estimate_hum(short, RATE) is None


def test_a_series_without_its_fundamental_is_not_hum():
    held_note = _drifting_hum(50.0, drift=0.0, harmonics=(3, 5))
    assert hum_subtract.estimate_hum(held_note + _speech_like(), RATE, nominal=50.0) is None


def test_the_estimate_follows_the_drift_with_no_step_between_frames():
    """The fit is overlap-added from 150 ms frames: its envelope moves smoothly, never jumps at a frame boundary."""
    hum = _drifting_hum(drift=0.3, harmonics=(1,))
    estimate = hum_subtract.estimate_hum(hum, RATE)
    # Sample-to-sample change of a 50 Hz sine of amplitude 0.05 is at most 2 pi 50 0.05 / RATE.
    slope_limit = 2 * np.pi * 50.0 * 0.05 / RATE
    assert np.max(np.abs(np.diff(estimate))) < 1.5 * slope_limit
    error = estimate - hum
    frame = int(hum_subtract.FRAME_S * RATE)
    per_frame = [np.sqrt(np.mean(error[slice(i, i + frame // 2)] ** 2)) for i in range(frame, len(error) - frame, frame // 2)]
    assert max(per_frame) < 0.1 * 0.05 / np.sqrt(2)


def test_the_tracked_phase_takes_the_offsets_between_frame_centres():
    starts = np.array([0, 100, 200])
    phase = hum_subtract.tracked_phase(50.0, np.array([0.0, 1.0, 0.0]), starts, 200, 400, RATE)
    frequency = np.diff(phase) * RATE / (2 * np.pi)
    assert np.all(np.abs(np.diff(frequency)) < 0.011)
    assert frequency.max() == pytest.approx(51.0, abs=1e-6)


def test_the_steady_amplitude_ignores_a_one_frame_burst():
    coefficients = np.full((20, 1), 1.0 + 0.5j)
    coefficients[10] = 50.0
    assert np.allclose(hum_subtract.steady(coefficients), 1.0 + 0.5j)


def test_overlapping_spans_are_joined_and_separate_ones_kept():
    span = defect_span_apply.Span
    found = [span(0, 100, (0,), 1.0, {"f0_hz": 50.0}), span(50, 200, (1, 0), 2.0), span(300, 400, (0,))]
    joined = hum_subtract.merged(found)
    assert [(s.start, s.end, s.channels, s.severity) for s in joined] == [(0, 200, (0, 1), 2.0), (300, 400, (0,), 0.0)]
    assert joined[0].meta == {"f0_hz": 50.0}
    apart = hum_subtract.merged([span(0, 100, (0,)), span(50, 200, (1,))])
    assert len(apart) == 2


def _write(path, signal):
    sf.write(str(path), np.stack([signal, signal], axis=1), RATE, subtype="FLOAT")
    return path


@pytest.fixture(name="stage_on")
def _stage_on(monkeypatch):
    monkeypatch.setattr(hum_subtract, "TWO_PASS_HUM_SUBTRACT", True)
    return monkeypatch


def _with_spans(monkeypatch, found):
    monkeypatch.setattr(defect_span_apply, "load", lambda strategy: {"events": []})
    monkeypatch.setattr(defect_span_apply, "spans_in_file", lambda _map, _kind, _wav: found)


def test_the_stage_subtracts_inside_the_span_only_and_ramps_in_without_a_step(tmp_path, stage_on):
    hum, speech = _drifting_hum(), _speech_like()
    source = _write(tmp_path / "in.wav", hum + speech)
    start, end = RATE, 5 * RATE
    _with_spans(stage_on, [defect_span_apply.Span(start, end, (0,), meta={"mains_hz": 50.0})])
    output = hum_subtract.apply_when_needed(source, tmp_path / "work", {})
    assert output != source
    before, after = sf.read(str(source))[0], sf.read(str(output))[0]
    change = before[:, 0] - after[:, 0]
    _assert_outside_untouched(before, after, change, start, end)
    inside = slice(start + int(0.2 * RATE), end - int(0.2 * RATE))
    assert _rms_db(after[inside, 0] - speech[inside], hum[inside]) < -20.0
    _assert_ramped(change, start, end)


def _assert_outside_untouched(before, after, change, start, end):
    """The other channel, and the channel's samples outside the span, are the source's to the bit."""
    assert np.array_equal(before[:, 1], after[:, 1])
    assert not np.any(change[:start])
    assert not np.any(change[end:])


def _assert_ramped(change, start, end):
    """The change fades in over the ramp after `start` and out before `end`: small at the edge, full past the ramp."""
    ramp = int(defect_span_apply.RAMP_S * RATE)
    tenth = ramp // 10
    full = np.sqrt(np.mean(change[slice(start + 2 * ramp, end - 2 * ramp)] ** 2))
    for edge in (change[slice(start, start + tenth)], change[slice(end - tenth, end)]):
        assert np.sqrt(np.mean(edge**2)) < 0.2 * full
    # No step anywhere: the change moves no faster than the hum it follows.
    assert np.max(np.abs(np.diff(change))) < 2 * np.pi * 250.0 * 0.05 / RATE * 4


def test_the_stage_keeps_the_input_when_off_without_spans_or_without_hum(tmp_path, monkeypatch, stage_on):
    source = _write(tmp_path / "in.wav", _speech_like())
    _with_spans(stage_on, [])
    assert hum_subtract.apply_when_needed(source, tmp_path / "work", {}) == source
    _with_spans(stage_on, [defect_span_apply.Span(0, 4 * RATE, (0, 1))])
    assert hum_subtract.apply_when_needed(source, tmp_path / "work", {}) == source
    assert not list((tmp_path / "work" / "hum_subtract").glob("*.wav"))
    monkeypatch.setattr(hum_subtract, "TWO_PASS_HUM_SUBTRACT", False)
    assert hum_subtract.apply_when_needed(source, tmp_path / "work", {}) == source


def test_a_failing_stage_keeps_the_input(tmp_path, stage_on):
    def broken(_strategy):
        raise ValueError("unreadable map")

    stage_on.setattr(defect_span_apply, "load", broken)
    source = tmp_path / "in.wav"
    assert hum_subtract.apply_when_needed(source, tmp_path / "work", {}) == source
