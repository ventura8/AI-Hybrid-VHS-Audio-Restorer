"""The buzz repair's speedups change no bit: Burg in place, LSAR's cached layout, and the process pool.

Each fast form is compared with the form it replaced (kept here as the reference) on seeded synthetic buzz, array
against array with `tobytes`, and the pooled stage's output samples against the serial one's.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest
import soundfile as sf

from modules import defect_span_apply, headswitch_buzz

RATE = 44100
NTSC_FIELD = 60000.0 / 1001.0


def _reference_burg(samples, order):
    """Burg as it was: a fresh array for every error and coefficient update."""
    forward, backward = samples[1:].astype(np.float64), samples[:-1].astype(np.float64)
    coefficients = np.ones(1)
    for _ in range(order):
        energy = float(forward @ forward + backward @ backward)
        reflection = -2.0 * float(forward @ backward) / energy if energy > 0.0 else 0.0
        extended = np.concatenate([coefficients, [0.0]])
        coefficients = extended + reflection * extended[::-1]
        forward, backward = (forward + reflection * backward)[1:], (backward + reflection * forward)[:-1]
    return coefficients


def _reference_lsar(window, start, gap, coefficients):
    """LSAR as it was: the banded layout rebuilt on every call."""
    order = len(coefficients) - 1
    piece = window[slice(start - order, start + gap + order)].copy()
    piece[slice(order, order + gap)] = 0.0
    known = np.convolve(piece, coefficients)[slice(order, order + gap + order)]
    column = np.zeros(gap + order)
    column[: order + 1] = coefficients
    rows = np.arange(gap + order)[:, None] - np.arange(gap)[None, :]
    on_unknown = np.where((rows >= 0) & (rows <= order), column[np.clip(rows, 0, order)], 0.0)
    normal = on_unknown.T @ on_unknown + 1e-9 * np.eye(gap)
    return np.linalg.solve(normal, -on_unknown.T @ known)


def _programme(seconds, seed):
    """A drifting tone pair over hiss, with a field-locked ringing glitch train on it."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    clean = 0.1 * np.sin(2 * np.pi * (220 + 5 * t) * t) + 0.05 * np.sin(2 * np.pi * 1310 * t) + 0.003 * rng.standard_normal(len(t))
    shape = 0.2 * np.exp(-np.arange(12) / 3.0) * (-1.0) ** np.arange(12)
    for start in np.arange(100.3 + 37 * seed, len(t) - 50, RATE / NTSC_FIELD):
        clean[slice(int(start), int(start) + 12)] += shape
    return clean


def _dot_ignores_alignment():
    """Whether NumPy's dot gives the same bits on a view at any offset as on a fresh copy; Accelerate (macOS arm64)
    does not, so the in-place Burg, whose errors are views into one buffer, can differ from the allocating form."""
    rng = np.random.default_rng(5)
    buffer = rng.standard_normal(4100)
    for offset in range(1, 8):
        view = buffer[slice(offset, offset + 4000)]
        fresh = view.copy()
        if float(view @ view) != float(fresh @ fresh):
            return False
    return True


@pytest.mark.skipif(not _dot_ignores_alignment(), reason="this BLAS's dot depends on the operands' memory alignment")
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_burg_in_place_is_bit_identical(seed):
    """Every coefficient of the in-place Burg is the allocating form's, to the bit, at the repair's order and context."""
    window = _programme(0.2, seed)[: 2 * headswitch_buzz.BURG_CONTEXT + 20]
    assert (
        headswitch_buzz.burg(window, headswitch_buzz.BURG_ORDER).tobytes() == _reference_burg(window, headswitch_buzz.BURG_ORDER).tobytes()
    )
    assert headswitch_buzz.burg(np.zeros(64), 7).tobytes() == _reference_burg(np.zeros(64), 7).tobytes()


@pytest.mark.parametrize("gap", [3, 8, 20])
def test_lsar_with_the_cached_layout_is_bit_identical(gap):
    """The fill with the cached layout is the rebuilt layout's, to the bit, twice over (the second from the cache)."""
    window = _programme(0.05, gap)
    order = 3 * gap + 2
    coefficients = np.concatenate(([1.0], np.random.default_rng(gap).normal(0, 0.1, order)))
    start = len(window) // 2
    for _ in range(2):
        assert (
            headswitch_buzz._lsar(window, start, gap, coefficients).tobytes() == _reference_lsar(window, start, gap, coefficients).tobytes()
        )


def test_pool_width_follows_the_work():
    """One process under the floor; above it the most jobs one span has, capped by the machine and the maximum."""
    short = defect_span_apply.Span(0, RATE, (0, 1))
    assert headswitch_buzz.pool_width([short], RATE) == 1
    stereo = defect_span_apply.Span(0, 30 * RATE, (0, 1))
    assert headswitch_buzz.pool_width([stereo], RATE) == min(2, headswitch_buzz.os.cpu_count() or 1)
    long_mono = defect_span_apply.Span(0, int(200 * RATE), (0,))
    assert headswitch_buzz.pool_width([long_mono], RATE) == min(4, headswitch_buzz.os.cpu_count() or 1)


def test_serial_mapper_is_the_builtin_map():
    """Width 1 never starts a process."""
    with headswitch_buzz._mapper(1) as (mapper, width):
        assert mapper is map
        assert width == 1


def _stereo_wav(path, seconds=2.0):
    audio = np.stack([_programme(seconds, 0), _programme(seconds, 1)], axis=1).astype(np.float32)
    sf.write(str(path), audio, RATE, subtype="FLOAT")
    return path


def _patched(source, target, spans, mapper, width):
    estimate = headswitch_buzz.functools.partial(headswitch_buzz._estimate, template=False)
    changed = defect_span_apply.patch(source, target, spans, estimate, 2000, mapper, width)
    return changed, sf.read(str(target), dtype="float32")[0]


def test_the_pool_writes_the_serial_bytes_whole_and_blocked(tmp_path, monkeypatch):
    """Both channels of a whole span, and a span estimated block by block two at a time, are the serial loop's bytes."""
    source = _stereo_wav(tmp_path / "in.wav")
    monkeypatch.setattr(defect_span_apply, "BLOCK_S", 0.4)
    monkeypatch.setattr(defect_span_apply, "BLOCK_OVERLAP_S", 0.05)
    spans = [defect_span_apply.Span(int(0.3 * RATE), int(1.7 * RATE), (0, 1))]
    serial = _patched(source, tmp_path / "serial.wav", spans, map, 1)
    with ProcessPoolExecutor(max_workers=2) as pool:
        pooled = _patched(source, tmp_path / "pooled.wav", spans, pool.map, 3)
    assert serial[0] == pooled[0] == 1
    assert serial[1].tobytes() == pooled[1].tobytes()
    monkeypatch.setattr(defect_span_apply, "BLOCK_S", 60.0)
    whole = _patched(source, tmp_path / "whole.wav", spans, map, 1)
    with ProcessPoolExecutor(max_workers=2) as pool:
        assert whole[1].tobytes() == _patched(source, tmp_path / "whole_pool.wav", spans, pool.map, 2)[1].tobytes()


def test_the_stage_with_a_pool_writes_the_serial_file(tmp_path, monkeypatch):
    """`apply_when_needed` over a stereo span writes the same samples with the pool as without it.

    The files' bytes differ only in the PEAK chunk's timestamp, which libsndfile writes on every run.
    """
    source = _stereo_wav(tmp_path / "in.wav")
    monkeypatch.setattr(headswitch_buzz, "TWO_PASS_BUZZ_REPAIR", True)
    event = {"type": "buzz", "start": int(0.3 * RATE), "end": int(1.7 * RATE), "channel": None, "severity": 1.0, "meta": {}}
    strategy = {"defect_map": {"version": 1, "sample_rate": RATE, "source_sha": "0" * 64, "events": [event]}}
    monkeypatch.setattr(headswitch_buzz, "POOL_MIN_S", 1e9)
    serial = headswitch_buzz.apply_when_needed(source, tmp_path / "serial", strategy=strategy)
    monkeypatch.setattr(headswitch_buzz, "POOL_MIN_S", 0.0)
    pooled = headswitch_buzz.apply_when_needed(source, tmp_path / "pooled", strategy=strategy)
    assert source not in (serial, pooled)
    assert sf.read(str(serial), dtype="float32")[0].tobytes() == sf.read(str(pooled), dtype="float32")[0].tobytes()
