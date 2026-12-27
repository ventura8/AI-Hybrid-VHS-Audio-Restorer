"""Review fixes to the wow correction (`modules/wow_correct.py`): failure handling and atomic writes."""

from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from modules import memory_guard, wow_correct
from modules.vhs_segments import Scene

RATE = 48000


def _source(tmp_path, seconds=1.0):
    path = tmp_path / "original.wav"
    data = 0.01 * np.random.default_rng(1).standard_normal((int(seconds * RATE), 2))
    sf.write(str(path), data.astype(np.float32), RATE, subtype="FLOAT")
    return path


def _segmentation(seconds=1.0):
    return SimpleNamespace(scenes=[Scene(0, int(seconds * RATE), "recording")])


def _boom(*_args, **_kwargs):
    raise RuntimeError("tracker broke")


def test_a_failed_correction_keeps_the_tape_with_a_warning(monkeypatch, tmp_path):
    monkeypatch.setattr(wow_correct.cfg, "TWO_PASS_WOW_CORRECT", True)
    monkeypatch.setattr(wow_correct, "correct_file", _boom)
    messages = []
    monkeypatch.setattr(wow_correct, "log_msg", lambda text, **kw: messages.append((text, kw.get("level"))))
    source = _source(tmp_path)
    assert wow_correct.apply(source, tmp_path, _segmentation()) == source
    assert messages
    assert messages[-1][1] == "WARNING"
    assert "tracker broke" in messages[-1][0]


def test_an_unrecoverable_failure_still_fails_the_file(monkeypatch, tmp_path):
    monkeypatch.setattr(wow_correct.cfg, "TWO_PASS_WOW_CORRECT", True)
    monkeypatch.setattr(wow_correct, "correct_file", _boom)

    def reraise(exc, _inputs=()):
        raise exc

    monkeypatch.setattr(memory_guard, "reraise_unrecoverable", reraise)
    source, segmentation = _source(tmp_path), _segmentation()
    with pytest.raises(RuntimeError, match="tracker broke"):
        wow_correct.apply(source, tmp_path, segmentation)


def test_a_failure_mid_write_leaves_no_partial_and_no_target(monkeypatch, tmp_path):
    source = _source(tmp_path)
    target = tmp_path / "two_pass" / "original_wow.wav"
    target.parent.mkdir()
    monkeypatch.setattr(wow_correct, "correct_span", _boom)
    with pytest.raises(RuntimeError):
        wow_correct.correct_file(source, target, [(0, RATE)])
    assert list(target.parent.iterdir()) == []


def test_a_written_correction_is_published_whole(tmp_path):
    source = _source(tmp_path)
    target = tmp_path / "out.wav"
    wow_correct.correct_file(source, target, [(0, RATE)])
    assert sf.info(str(target)).frames == RATE
    assert [path.name for path in tmp_path.iterdir() if "partial" in path.name] == []


def _reference_pll(baseband, rate):
    """The loop as `_discriminate` and `_advance` step it, one call each per sample."""
    w0 = wow_correct.LOOP_BANDWIDTH_HZ / wow_correct.LOOP_BN_PER_W0
    gains = (wow_correct.LOOP_B3 * w0, wow_correct.LOOP_A3 * w0 * w0, w0**3)
    state = [float(np.angle(baseband[0])), wow_correct._initial_frequency(baseband, rate), 0.0]
    estimate = np.empty(len(baseband))
    for index, value in enumerate(baseband):
        error = wow_correct._discriminate(value.real, value.imag, state[0])
        estimate[index] = state[0] + error
        wow_correct._advance(state, error, gains, 1.0 / rate)
    return estimate


def test_the_inlined_pll_matches_the_stepped_loop_bit_for_bit():
    rng = np.random.default_rng(2)
    times = np.arange(6000) / 1500.0
    baseband = np.exp(1j * (2.0 * np.pi * 3.0 * times + 0.4 * np.sin(2.0 * np.pi * 1.0 * times)))
    baseband = baseband + 0.05 * (rng.standard_normal(6000) + 1j * rng.standard_normal(6000))
    np.testing.assert_array_equal(wow_correct.pll(baseband, 1500.0), _reference_pll(baseband, 1500.0))
    assert len(wow_correct.pll(np.zeros(0, dtype=complex), 1500.0)) == 0


def _whole_resample(context, positions):
    """The resampler as it read before: the whole context padded and cast to float64 at once."""
    padded = np.pad(np.asarray(context, dtype=np.float64), ((wow_correct.TAPS, wow_correct.TAPS), (0, 0)))
    return wow_correct._resample_chunk(padded, positions, wow_correct._sinc_table())


def test_the_chunked_resampler_matches_the_whole_context_read(monkeypatch):
    monkeypatch.setattr(wow_correct, "CHUNK", 1000)
    context = np.random.default_rng(3).standard_normal((5000, 2)).astype(np.float32)
    positions = np.cumsum(np.full(4990, 1.0) + 0.003 * np.sin(np.arange(4990) / 300.0)) - 1.0
    np.testing.assert_array_equal(wow_correct.variable_resample(context, positions), _whole_resample(context, positions))
    assert wow_correct.variable_resample(context, np.zeros(0)).shape == (0, 2)


def test_a_streamed_scene_matches_the_whole_scene_read(monkeypatch, tmp_path):
    """The corrected file is the same whether the scene is copied, mixed and warped in one block or in many."""
    source = tmp_path / "tape.wav"
    times = np.arange(RATE * 6) / RATE
    tape = 0.1 * np.sin(2.0 * np.pi * 440.0 * times)
    sf.write(str(source), np.stack([tape, 0.5 * tape], axis=1).astype(np.float32), RATE, subtype="FLOAT")
    found = (np.arange(0.0, RATE * 6 + 33, 32.0), np.arange(0.0, RATE * 6 + 33, 32.0) * 0.9999)
    monkeypatch.setattr(wow_correct, "warp_knots", lambda *_args: found)
    whole = wow_correct.correct_file(source, tmp_path / "whole.wav", [(RATE, RATE * 5)])
    monkeypatch.setattr(wow_correct, "COPY_BLOCK", 7000)
    monkeypatch.setattr(wow_correct, "CHUNK", 3000)
    blocks = wow_correct.correct_file(source, tmp_path / "blocks.wav", [(RATE, RATE * 5)])
    np.testing.assert_array_equal(sf.read(str(whole))[0], sf.read(str(blocks))[0])


def test_the_streamed_welch_matches_scipy(monkeypatch):
    from scipy.signal import welch

    from modules import wow_spectra

    monkeypatch.setattr(wow_spectra, "BLOCK_FRAMES", 7)
    samples = np.random.default_rng(4).standard_normal(4096 * 40 + 123).astype(np.float32)
    freqs, psd = wow_spectra.streamed_welch(samples, RATE, 4096)
    expected_freqs, expected = welch(samples.astype(np.float64), RATE, nperseg=4096)
    np.testing.assert_array_equal(freqs, expected_freqs)
    np.testing.assert_allclose(psd, expected, rtol=1e-9)
    assert (
        wow_spectra.streamed_welch(samples[:100], RATE, 64)[1].shape == welch(samples[:100].astype(np.float64), RATE, nperseg=64)[1].shape
    )


def _wow_knots(length, depth=0.004, hz=0.5):
    """Knots of a 0.4 % wow at 0.5 Hz over `length` samples (decimation 32)."""
    speed = 1.0 + depth * np.sin(2.0 * np.pi * hz * np.arange(length // 32 + 2) * 32 / RATE)
    return wow_correct.knots(speed / speed.mean(), 32, length)


def _click_tape(tmp_path, length, click):
    times = np.arange(length) / RATE
    tape = 0.2 * np.sin(2.0 * np.pi * 300.0 * times)
    tape[slice(click, click + 4)] += 0.8
    source = tmp_path / "raw.wav"
    sf.write(str(source), np.stack([tape, tape], axis=1).astype(np.float32), RATE, subtype="FLOAT")
    return source


def test_a_click_survives_the_warp_and_is_repaired_on_target(monkeypatch, tmp_path):
    """The defect map counts raw-tape samples; carried through the saved warp it lands on the click in the corrected
    tape, which event repair then removes. Read raw, the refill lands beside the click and the click stays."""
    from modules import event_repair, wow_warp

    length, click = RATE * 4, RATE + 1234
    source = _click_tape(tmp_path, length, click)
    monkeypatch.setattr(wow_correct, "warp_knots", lambda mono, _rate, _number: _wow_knots(len(mono)))
    corrected = wow_correct.correct_file(source, tmp_path / "original_wow.wav", [(0, length)])
    audio = sf.read(str(corrected), dtype="float32", always_2d=True)[0]
    raw_map = {"version": 2, "sample_rate": RATE, "events": [{"type": "click", "start": click, "end": click + 4, "channel": None}]}
    warped = wow_warp.warp_map(raw_map, wow_warp.load_warp(tmp_path))
    moved = warped["events"][0]
    assert abs(moved["start"] - click) > 20
    peak = int(np.argmax(np.abs(np.diff(audio[slice(click - 400, click + 400), 0])))) + click - 400
    assert moved["start"] - 3 <= peak <= moved["end"] + 3
    on_target, _count = event_repair.repair_array(audio, RATE, warped)
    beside, _count = event_repair.repair_array(audio, RATE, raw_map)
    window = slice(moved["start"] - 8, moved["end"] + 8)
    assert np.max(np.abs(on_target[window, 0])) < 0.25
    assert np.max(np.abs(beside[window, 0])) > 0.5


def test_the_warp_maps_both_ways_and_leaves_unwarped_samples(tmp_path):
    from modules import wow_warp

    times, material = _wow_knots(RATE)
    wow_warp.save_warp(tmp_path / wow_warp.WARP_NAME, [(RATE, 2 * RATE, times, material)], RATE)
    warp = wow_warp.load_warp(tmp_path)
    raw = np.array([10.0, RATE + 5000.0, RATE + 30000.0, 3 * RATE])
    forward = warp.forward(raw)
    assert forward[0] == 10.0
    assert forward[-1] == 3 * RATE
    np.testing.assert_allclose(warp.inverse(forward), raw, atol=1e-6)
    np.testing.assert_allclose(warp.forward(raw / 2, RATE // 2), forward / 2, atol=1e-6)


def test_no_corrected_scene_leaves_no_warp_and_moves_nothing(tmp_path):
    from modules import wow_warp

    times, material = _wow_knots(RATE)
    wow_warp.save_warp(tmp_path / wow_warp.WARP_NAME, [(RATE, 2 * RATE, times, material)], RATE)
    warp = wow_warp.load_warp(tmp_path)
    assert wow_warp.save_warp(tmp_path / wow_warp.WARP_NAME, [], RATE) is None
    assert wow_warp.load_warp(tmp_path) is None
    assert wow_warp.warp_map({"events": []}, None) == {"events": []}
    assert wow_warp.warp_map({"sample_rate": RATE, "events": ["junk"]}, warp)["events"] == ["junk"]


def test_the_timeline_reads_the_row_of_the_raw_sample(monkeypatch, tmp_path):
    """A render of the corrected tape asks for the analysis row pass 1 read at the raw sample its time came from."""
    import json

    from modules import analysis_timeline, two_pass_maps, wow_warp

    times, material = _wow_knots(RATE * 4)
    folder = tmp_path / "two_pass"
    folder.mkdir()
    wow_warp.save_warp(folder / wow_warp.WARP_NAME, [(0, RATE * 4, times, material)], RATE)
    monkeypatch.setattr(two_pass_maps.cfg, "TWO_PASS_TRACKED_PRINT", True)
    monkeypatch.setattr(two_pass_maps.cfg, "TWO_PASS_WOW_CORRECT", True)
    two_pass_maps.write_timeline(folder, folder / "render", [(0, RATE * 4, 0)])
    document = json.loads((folder / "render" / "timeline.json").read_text(encoding="utf-8"))
    assert document["warp"] == str(folder / wow_warp.WARP_NAME)
    pieces = [(0, RATE * 4, 0)]
    plain = analysis_timeline.Timeline(RATE, 4800, {"level_db": np.zeros(40)}, None, None, pieces)
    warped = analysis_timeline.Timeline(RATE, 4800, {"level_db": np.zeros(40)}, None, None, pieces, wow_warp.load_warp(folder))
    seconds = np.array([1.0])
    expected = wow_warp.load_warp(folder).inverse(plain.tape_samples(seconds))
    np.testing.assert_allclose(warped.tape_samples(seconds), expected)
    assert abs(expected[0] - plain.tape_samples(seconds)[0]) > 20
    monkeypatch.setattr(two_pass_maps.cfg, "TWO_PASS_WOW_CORRECT", False)
    assert two_pass_maps.tape_warp(folder) is None


def test_a_scene_the_tracker_fails_on_is_copied_unchanged(monkeypatch, tmp_path):
    source = _click_tape(tmp_path, RATE, RATE // 2)
    monkeypatch.setattr(wow_correct, "warp_knots", _boom)
    out = wow_correct.correct_file(source, tmp_path / "out.wav", [(0, RATE)])
    np.testing.assert_array_equal(sf.read(str(out))[0], sf.read(str(source))[0])
    assert not (tmp_path / "wow_warp.npz").exists()
