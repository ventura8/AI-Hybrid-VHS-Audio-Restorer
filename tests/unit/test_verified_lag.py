"""The unmask pass follows the channel move of an engine that aligns the channels itself (cathar)."""

import numpy as np
import pytest
import soundfile as sf

from modules import two_pass, verified_lag, verified_repair

RATE = 44100
CLICK = 2 * RATE + 411


def _programme(seconds=4):
    rng = np.random.default_rng(5)
    left = np.convolve(rng.standard_normal(seconds * RATE), np.hanning(12), mode="same")
    return (0.05 * np.column_stack([left, 0.8 * left])).astype(np.float32)


def _moved(audio, lags):
    """`audio` with each channel late by its own of `lags` (early when negative)."""
    return np.column_stack([np.roll(channel, lag) for channel, lag in zip(audio.T, lags)]).astype(np.float32)


def _write(path, audio, rate=RATE):
    sf.write(path, audio, rate, subtype="FLOAT")
    return path


@pytest.mark.parametrize("lags", [(0, 0), (0, 20), (0, -8), (22, 0), (0, 200)])
def test_the_move_of_each_channel_is_read_through_denoising(tmp_path, lags):
    source = _programme()
    noise = 0.02 * np.random.default_rng(9).standard_normal(source.shape).astype(np.float32)
    before = _write(tmp_path / "in.wav", source + noise)
    assert verified_lag.channel_lags(before, _write(tmp_path / "out.wav", _moved(source, lags)), 5.0) == lags


def test_a_small_move_an_unrelated_output_silence_and_other_formats_read_no_move(tmp_path):
    source = _programme()
    before = _write(tmp_path / "in.wav", source)
    unrelated = np.random.default_rng(1).standard_normal(source.shape) * 0.05
    for name, audio, rate in (
        ("one", _moved(source, (0, 1)), RATE),
        ("other", unrelated, RATE),
        ("silent", np.zeros_like(source), RATE),
        ("mono", source[:, :1], RATE),
        ("rate", source, 48000),
    ):
        assert verified_lag.channel_lags(before, _write(tmp_path / f"{name}.wav", audio, rate), 5.0) == (0, 0)


def test_a_move_is_counted_in_samples_at_44_1_khz(tmp_path):
    source = _programme()
    before = _write(tmp_path / "in.wav", source, 88200)
    assert verified_lag.channel_lags(before, _write(tmp_path / "out.wav", _moved(source, (0, 40)), 88200), 5.0) == (0, 20)


def test_a_file_shorter_than_a_window_is_read(tmp_path):
    source = _programme()[:20000]
    before = _write(tmp_path / "in.wav", source)
    assert verified_lag.channel_lags(before, _write(tmp_path / "out.wav", _moved(source, (0, 12))), 5.0) == (0, 12)


def _strategy():
    event = {"type": "click", "start": CLICK, "end": CLICK + 3, "channel": 1, "severity": 30.0, "meta": {}}
    held = {"version": 2, "sample_rate": RATE, "events": [event]}
    return {verified_repair.DONE_KEY: True, verified_repair.MAP_KEY: held, "precondition_filters": {"azimuth_delay_ms": 0.5}}


def _unmasked(tmp_path, **arguments):
    """What the unmask pass leaves of a click on the channel cathar moved 20 samples late."""
    clean = _programme()
    output = clean.copy()
    output[slice(CLICK, CLICK + 3), 1] += np.float32([0.6, -0.5, 0.3])
    before = _write(tmp_path / "clean.wav", clean)
    after = _write(tmp_path / "engine.wav", _moved(output, (0, 20)))
    arguments = {key: before for key in arguments}
    repaired = verified_repair.after_engine(after, _strategy(), tmp_path / "planned_cathar", **arguments)
    written = sf.read(repaired, dtype="float32")[0]
    return np.max(np.abs(written[slice(CLICK + 20, CLICK + 23), 1]))


def test_an_unmasked_click_is_repaired_where_the_engine_moved_it(tmp_path, monkeypatch):
    assert _unmasked(tmp_path, moved_from=True) < 0.2
    # Read on the source's timeline, the pass looks 20 samples beside the click.
    assert _unmasked(tmp_path) > 0.4
    monkeypatch.setattr(verified_repair.cfg, "CATHAR_ENABLE_AZIMUTH", False)
    assert _unmasked(tmp_path, moved_from=True) > 0.4


def test_an_event_moved_before_the_start_of_the_tape_is_cut_there():
    assert verified_repair._place({"start": -5, "end": 3}, 1.0, 100) == {"start": 0, "end": 3}
    assert verified_repair._place({"start": -9, "end": -5}, 1.0, 100) is None


@pytest.mark.parametrize(("engine", "handed"), [(two_pass.CATHAR, True), (two_pass.APL, False)])
def test_only_cathars_input_is_handed_to_the_unmask_pass(tmp_path, monkeypatch, engine, handed):
    clean = tmp_path / "clean.wav"
    seen = []

    class _Processing:
        @staticmethod
        def _resolve_preconditioned_audio(*_args):
            return clean, {}

    class _Mode:
        @staticmethod
        def restore_step(_strategy):
            return (lambda _clean, out_dir, total_duration: out_dir / "out.wav"), "restored"

    monkeypatch.setattr(two_pass, "_mode", lambda _engine: _Mode)
    monkeypatch.setattr(two_pass.verified_repair, "after_engine", lambda output, _s, _f, moved_from, _in: seen.append(moved_from) or output)
    two_pass._chain(_Processing, (clean, tmp_path / "group", tmp_path), engine, {}, 1.0)
    two_pass.PRECONDITIONED.pop(str(tmp_path / "group"), None)
    assert seen == [clean if handed else None]
