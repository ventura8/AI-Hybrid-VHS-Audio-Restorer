"""The ear judge's memory cut (in-place centring and gain match, one float64 copy per side, no digest copy) keeps
every reading and verdict bit for bit: each case is judged by the shipped code and by the copying arithmetic it
replaced (`_copying_aligned_pair`, verbatim from v1.5.1 84c426a1), and the two must match exactly."""

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from modules.ear import audio_io, judge, judge_memo, pair_alignment
from modules.ear.align import _match_gain

RATE = 44100
REALISTIC = Path(os.environ.get("AI_RESTORE_REALISTIC_V2", Path(__file__).resolve().parents[2] / "artifacts" / "realistic-v2"))


def _copying_aligned_pair(source, output, rate=audio_io.NATIVE_RATE, method=None, prior_s=None):
    prior = None if prior_s is None else int(round(prior_s * rate))
    source, output = np.asarray(source, dtype=np.float64), np.asarray(output, dtype=np.float64)
    aligned_source, aligned_output, alignment = pair_alignment.align(source, output, rate, method, prior)
    aligned_source, aligned_output = audio_io.span_centred(source, output, aligned_source, aligned_output, alignment)
    matched = _match_gain(aligned_source, aligned_output)
    return aligned_source.astype(np.float32), matched.astype(np.float32), alignment


def _programme(seconds, seed, rate=RATE):
    """Syllable-modulated tones over hiss, with pauses: speech-like enough for every reading to fire."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * rate)) / rate
    envelope = (np.sin(2 * np.pi * 3.0 * t) > 0.2) * (np.sin(2 * np.pi * 0.21 * t) > -0.3)
    voice = sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate((180.0, 360.0, 720.0, 2400.0), 1))
    return (0.2 * envelope * voice + 0.01 * rng.standard_normal(len(t)) + 0.003).astype(np.float32)


def _render(source, lag, seed):
    rng = np.random.default_rng(seed)
    out = 0.7 * source + 0.002 * rng.standard_normal(len(source)).astype(np.float32)
    out = (
        np.concatenate((np.zeros(lag, np.float32), out[: len(out) - lag]))
        if lag >= 0
        else np.concatenate((out[-lag:], np.zeros(-lag, np.float32)))
    )
    return out.astype(np.float32)


def _write(path, mono, rate=RATE, channels=2):
    sf.write(str(path), np.repeat(mono[:, None], channels, axis=1), rate, subtype="FLOAT")
    return path


def _both_ways(monkeypatch, source_wav, output_wav):
    """`(shipped verdict, copying verdict)` of one pair, the memo cleared before each."""
    judge_memo.clear()
    shipped = judge.judge(source_wav, output_wav)
    judge_memo.clear()
    with monkeypatch.context() as patch:
        patch.setattr(audio_io, "aligned_pair", _copying_aligned_pair)
        source, rate = judge._mono(source_wav)
        output, out_rate = judge._mono(output_wav)
        copying = judge._judged(source, judge._to_rate(output, out_rate, rate), rate)
    judge_memo.clear()
    return shipped, copying


def _assert_identical(shipped, copying):
    assert shipped.readings.keys() == copying.readings.keys()
    for key, value in shipped.readings.items():
        assert np.array_equal(np.float64(value), np.float64(copying.readings[key]), equal_nan=True), key
    assert (shipped.trips, shipped.distance, shipped.tie, shipped.music) == (copying.trips, copying.distance, copying.tie, copying.music)


@pytest.mark.parametrize(
    ("lag", "method", "out_rate"), [(0, None, RATE), (219, None, RATE), (-150, None, RATE), (219, "xcorr_head", RATE), (0, None, 48000)]
)
def test_every_reading_and_verdict_is_the_copying_arithmetics(tmp_path, monkeypatch, lag, method, out_rate):
    if method:
        monkeypatch.setenv("AI_RESTORE_ALIGN_METHOD", method)
    source = _programme(40.0, 1)
    output = _render(source, lag, 2)
    if out_rate != RATE:
        output = judge._to_rate(output, RATE, out_rate)
    shipped, copying = _both_ways(monkeypatch, _write(tmp_path / "s.wav", source), _write(tmp_path / "o.wav", output, out_rate))
    assert shipped.readings
    _assert_identical(shipped, copying)


def test_the_aligned_pair_is_the_copying_pair_sample_for_sample():
    source = _programme(20.0, 3)
    for lag in (0, 219, -150, 5000):
        output = _render(source, lag, 4)
        shipped = audio_io.aligned_pair(source, output, RATE)
        copying = _copying_aligned_pair(source, output, RATE)
        assert all(np.array_equal(a, b) for a, b in zip(shipped[:2], copying[:2]))
        assert shipped[2] == copying[2]


def test_a_float64_pair_is_copied_unless_handed_over():
    source = _programme(20.0, 5).astype(np.float64)
    output = _render(source.astype(np.float32), 219, 6).astype(np.float64)
    kept = (source.copy(), output.copy())
    audio_io.aligned_pair(source, output, RATE)
    assert np.array_equal(source, kept[0])
    assert np.array_equal(output, kept[1])
    handed = audio_io.aligned_pair(source, output, RATE, owned=True)
    assert all(np.array_equal(a, b) for a, b in zip(handed[:2], _copying_aligned_pair(*kept, RATE)[:2]))


def test_a_pair_under_the_window_is_not_read(tmp_path):
    short = _programme(5.0, 7)
    judge_memo.clear()
    assert judge.judge(_write(tmp_path / "s.wav", short), _write(tmp_path / "o.wav", short)).distance is None


def test_the_digest_reads_the_buffer_as_tobytes_did():
    base = np.arange(12, dtype=np.float32).reshape(3, 4)
    import hashlib

    sha = hashlib.sha256()
    for array in (base, base.T):
        array = np.ascontiguousarray(array)
        sha.update(f"{array.dtype.str}{array.shape}".encode())
        sha.update(array.tobytes())
    assert judge_memo.digest(base, base.T) == sha.hexdigest()


def _fixture_pairs(limit=6):
    files = sorted(REALISTIC.glob("en/*_vhs.wav"))[:limit] if REALISTIC.is_dir() else []
    return [(vhs, vhs.with_name(vhs.name.replace("_vhs", "_target"))) for vhs in files]


@pytest.mark.skipif(not _fixture_pairs(), reason="artifacts/realistic-v2 is not provisioned")
@pytest.mark.parametrize("index", range(6))
def test_realistic_fixture_readings_are_the_copying_arithmetics(monkeypatch, index):
    pairs = _fixture_pairs()
    if index >= len(pairs):
        pytest.skip("fewer fixtures")
    _assert_identical(*_both_ways(monkeypatch, *pairs[index]))
