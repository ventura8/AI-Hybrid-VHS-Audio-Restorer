"""The app's ear judge reads R1 spectral balance with R0's programme bandwidth and the analog mute guard, like the runner."""

import numpy as np
import pytest
import soundfile as sf

from modules.ear import audio_io, balance_metrics, judge, judge_memo, judge_tape, mute_guard, source_profile
from scripts.restoration_quality import runner
from tests.unit.test_restoration_quality_runner_mute import _muted, _restored
from tests.unit.test_restoration_quality_runner_v3 import _registry

RATE = 44100


def _write_wav(path, mono, rate=RATE):
    sf.write(str(path), np.asarray(mono, dtype=np.float32), rate, subtype="FLOAT")
    return path


def _bandlimited_pair(tmp_path, seconds=20.0, top_hz=1200.0):
    rng = np.random.default_rng(7)
    t = np.arange(int(seconds * RATE)) / RATE
    count = int(top_hz // 150.0)
    voice = sum(np.sin(2 * np.pi * 150.0 * k * t + rng.uniform(0.0, 2 * np.pi)) / k for k in range(1, count + 1))
    gate = ((t % 2.0) < 1.3).astype(np.float64)
    clean = 0.08 * voice * gate
    hiss = 3e-3 * rng.standard_normal(len(t))
    return _write_wav(tmp_path / "src.wav", clean + hiss), _write_wav(tmp_path / "out.wav", clean + 0.1 * hiss)


def _spy_profile_and_balance(monkeypatch, cap_hz):
    profile_calls, seen_caps = [], []
    real_profile, real_balance = source_profile.capture_profile, balance_metrics.balance_readings

    def fake_profile(audio, rate):
        profile_calls.append(1)
        return {**real_profile(audio, rate), "prog_bandwidth_hz": cap_hz}

    def fake_balance(src, out, rate, bandwidth_hz=None):
        seen_caps.append(bandwidth_hz)
        return real_balance(src, out, rate, bandwidth_hz)

    monkeypatch.setattr(source_profile, "capture_profile", fake_profile)
    monkeypatch.setattr(balance_metrics, "balance_readings", fake_balance)
    return profile_calls, seen_caps


def test_judge_reads_source_bandwidth_once_and_passes_it_to_balance(tmp_path, monkeypatch):
    """`capture_profile` runs once on the source side, and every window's balance call takes its `prog_bandwidth_hz`."""
    src, out = _bandlimited_pair(tmp_path, seconds=30.0)
    profile_calls, seen_caps = _spy_profile_and_balance(monkeypatch, 1400.0)
    judge_memo.clear()
    verdict = judge.judge(src, out)
    judge_memo.clear()
    assert len(profile_calls) == 1
    assert len(seen_caps) > 1
    assert set(seen_caps) == {1400.0}
    assert {"balance_tilt_db_oct.output.median", "balance_top_db.output.median"}.isdisjoint(verdict.readings)


def test_judge_balance_matches_runner_on_bandlimited_programme(tmp_path):
    """On a low-bandwidth source, judge and runner mask the same high balance readings and agree on body."""
    src, out = _bandlimited_pair(tmp_path, seconds=20.0, top_hz=1200.0)
    judge_memo.clear()
    verdict = judge.judge(src, out)
    judge_memo.clear()
    card, _pair = runner.score_pair(src, out, families=("dsp",), registry=_registry(), cache_dir=tmp_path / "cache")
    for name in ("balance_tilt_db_oct", "balance_presence_db", "balance_air_db", "balance_top_db"):
        assert (f"{name}.output.median" in verdict.readings) == (f"dsp.{name}" in card.aggregate)
    assert verdict.readings["balance_body_db.output.median"] == pytest.approx(
        card.aggregate["dsp.balance_body_db"]["output"]["median"], abs=1e-4
    )


def test_judge_skips_balance_on_muted_windows_like_runner(tmp_path):
    """A 15 s pair with a 2 s analog mute skips R1 on both windows in judge, matching the runner."""
    source, output = _restored(15.0)
    src = _write_wav(tmp_path / "src.wav", _muted(source, 13.0, 2.0))
    out = _write_wav(tmp_path / "out.wav", _muted(output, 13.0, 2.0))
    judge_memo.clear()
    verdict = judge.judge(src, out)
    judge_memo.clear()
    card, _pair = runner.score_pair(src, out, families=("dsp",), registry=_registry(), cache_dir=tmp_path / "cache")
    assert {"balance_tilt_db_oct.output.median", "balance_top_db.output.median"}.isdisjoint(verdict.readings)
    assert {"dsp.balance_tilt_db_oct", "dsp.balance_top_db"}.isdisjoint(card.aggregate)


def test_tape_context_supplies_whole_tape_bandwidth_and_mute_floor(tmp_path, monkeypatch):
    """With `judge_tape.TapeSide`, the span uses the whole tape's bandwidth and mute floor without re-reading R0."""
    source, output = _restored(40.0)
    whole_src = _write_wav(tmp_path / "whole_src.wav", source)
    whole_out = _write_wav(tmp_path / "whole_out.wav", output)
    # 4 s mute in 15 s owns both windows and p25 on the span alone, so only the whole tape's floor catches it.
    span_src = _write_wav(tmp_path / "span_src.wav", _muted(source[: 15 * RATE], 11.0, 4.0))
    span_out = _write_wav(tmp_path / "span_out.wav", _muted(output[: 15 * RATE], 11.0, 4.0))
    judge_memo.clear()
    tape = judge_tape.side(whole_src, whole_out)
    monkeypatch.setattr(source_profile, "capture_profile", lambda *_a: pytest.fail("span must not re-read capture_profile"))
    verdict = judge.judge(span_src, span_out, tape=tape)
    judge_memo.clear()
    assert tape.source.mute_floor_db is not None
    assert "balance_tilt_db_oct.output.median" not in verdict.readings
    assert "balance_top_db.output.median" not in verdict.readings


def test_tape_context_bandwidth_masks_span_balance(tmp_path):
    """A whole-tape `prog_bandwidth_hz` under 1408 Hz masks the span's tilt and presence readings."""
    source, output = _restored(20.0)
    src, out = _write_wav(tmp_path / "src.wav", source), _write_wav(tmp_path / "out.wav", output)
    judge_memo.clear()
    tape = judge_tape.side(src, out)
    narrow = judge_tape.TapeSource(RATE, {**tape.source.profile, "prog_bandwidth_hz": 1300.0}, tape.source.anchor, tape.source.loud_db, "n")
    verdict = judge.judge(src, out, tape=judge_tape.TapeSide(narrow, tape.out_loud_db))
    judge_memo.clear()
    assert "balance_tilt_db_oct.output.median" not in verdict.readings
    assert "balance_presence_db.output.median" not in verdict.readings
    assert "balance_body_db.output.median" in verdict.readings


def test_balance_context_returns_none_without_tape_or_on_rate_mismatch():
    source = judge_tape.TapeSource(44100, {"prog_bandwidth_hz": 4000.0}, None, -20.0, "d", -45.0)
    tape = judge_tape.TapeSide(source, -20.0)
    assert judge_tape.balance_context(None, 44100) is None
    assert judge_tape.balance_context(tape, 48000) is None
    assert judge_tape.balance_context(tape, 44100) == (4000.0, -45.0)


def test_mute_guard_span_floor_handles_disjoint_and_empty_windows():
    source, _output = _restored(25.0)
    disjoint = [audio_io.Window(1, 15.0, 20.0), audio_io.Window(0, 0.0, 5.0), audio_io.Window(2, 30.0, 35.0)]
    expected = mute_guard.live_levels_db(np.concatenate([source[: 5 * RATE], source[slice(15 * RATE, 20 * RATE)]]), RATE)
    assert mute_guard.span_floor_db(source, RATE, disjoint) == pytest.approx(float(np.percentile(expected, 25.0)))
    assert mute_guard.span_floor_db(source, RATE, [audio_io.Window(0, 30.0, 35.0)]) is None
