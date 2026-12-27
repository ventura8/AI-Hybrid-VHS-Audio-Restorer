"""The ear pick's memos (`modules/ear/judge_memo.py`) keep every verdict bit for bit."""

import numpy as np
import soundfile as sf

from modules.ear import judge, judge_memo

RATE = 16000


def _tape(path, seed, seconds=16.0, hiss=0.02):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    speech = 0.3 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 0.5 * t) > 0)
    sf.write(str(path), (speech + hiss * rng.standard_normal(len(t))).astype(np.float32), RATE, subtype="FLOAT")
    return path


def _fresh(source, output):
    judge_memo.clear()
    verdict = judge.judge(source, output)
    judge_memo.clear()
    return verdict


def test_memoised_verdicts_equal_fresh_ones(tmp_path):
    source = _tape(tmp_path / "src.wav", 1)
    held = _tape(tmp_path / "held.wav", 2, hiss=0.01)
    render = _tape(tmp_path / "render.wav", 3, hiss=0.005)
    expected = [_fresh(source, held), _fresh(source, render), _fresh(source, held)]
    judge_memo.clear()
    got = [judge.judge(source, held), judge.judge(source, render), judge.judge(source, held)]
    assert got == expected
    assert expected[0].readings
    assert expected[0] != expected[1]
    judge_memo.clear()


def test_source_side_memo_hits_and_matches(tmp_path, monkeypatch):
    source = _tape(tmp_path / "src.wav", 1)
    calls = []
    real = judge._source_side
    monkeypatch.setattr(judge, "_source_side", lambda audio, rate: calls.append(1) or real(audio, rate))
    judge_memo.clear()
    first = judge.judge(source, _tape(tmp_path / "a.wav", 4, hiss=0.01))
    second = judge.judge(source, _tape(tmp_path / "b.wav", 5, hiss=0.008))
    assert len(calls) == 1
    assert first == _fresh(source, tmp_path / "a.wav")
    assert second == _fresh(source, tmp_path / "b.wav")


def test_verdict_copy_cannot_change_the_memo(tmp_path):
    source = _tape(tmp_path / "src.wav", 1)
    out = _tape(tmp_path / "out.wav", 2)
    judge_memo.clear()
    first = judge.judge(source, out)
    first.readings.clear()
    assert judge.judge(source, out).readings
    judge_memo.clear()


def test_eviction_keeps_the_newest(monkeypatch):
    monkeypatch.setattr(judge_memo, "MAX_ENTRIES", 2)
    judge_memo.clear()
    got = [judge_memo.source_side(key, key.upper) for key in ("a", "b", "c")]
    assert got == ["A", "B", "C"]
    assert list(judge_memo._SOURCE) == ["b", "c"]


def test_a_hit_is_kept_newest_and_clear_forgets(monkeypatch):
    monkeypatch.setattr(judge_memo, "MAX_ENTRIES", 2)
    judge_memo.clear()
    judge_memo.source_side("b", lambda: "B")
    judge_memo.source_side("c", lambda: "C")
    assert judge_memo.source_side("b", lambda: "fresh") == "B"
    assert list(judge_memo._SOURCE) == ["c", "b"]
    judge_memo.clear()
    assert not judge_memo._SOURCE
    assert not judge_memo._VERDICT


def test_digest_tells_dtype_shape_and_bytes_apart():
    base = np.zeros(4, dtype=np.float32)
    keys = {judge_memo.digest(base), judge_memo.digest(base.astype(np.float64)), judge_memo.digest(base.reshape(2, 2))}
    keys.add(judge_memo.digest(base + 1))
    assert len(keys) == 4
    assert judge_memo.digest(base, base) != judge_memo.digest(base)


def test_cached_returns_the_first_compute():
    calls = []
    judge_memo.clear()
    first = judge_memo.cached("k", lambda: calls.append(1) or "v")
    second = judge_memo.cached("k", lambda: calls.append(2) or "w")
    judge_memo.clear()
    assert first == second == "v"
    assert calls == [1]


def test_stft_memo_matches_and_hands_out_a_copy():
    from modules.ear import hiss_floor

    audio = np.linspace(-0.2, 0.2, 4096)
    judge_memo.clear()
    _freqs, power = hiss_floor.stft_power(audio, RATE)
    power[:] = 0
    _again, held = hiss_floor.stft_power(audio, RATE)
    judge_memo.clear()
    fresh = hiss_floor._stft_power_now(audio, RATE)
    np.testing.assert_array_equal(held, fresh[1])
    assert np.any(held)
