"""The judge's whole-file signals on disk (`judge.Scratch`) and the blocked loud level (`hiss_floor.loud_db`) keep
every reading and verdict bit for bit: each pair is judged on disk-backed arrays and on RAM arrays (`np.empty`, the
v1.5.1 path), and the loud level is read blocked and as the whole-file formula it replaced."""

import dataclasses
import json
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from modules.ear import auditory, hiss_floor, judge, judge_memo

RATE = 44100


def _programme(seconds, seed, rate=RATE):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * rate)) / rate
    envelope = (np.sin(2 * np.pi * 3.0 * t) > 0.2) * (np.sin(2 * np.pi * 0.21 * t) > -0.3)
    voice = sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate((180.0, 360.0, 720.0, 2400.0), 1))
    return (0.2 * envelope * voice + 0.01 * rng.standard_normal(len(t)) + 0.003).astype(np.float32)


def _render(source, lag, seed):
    rng = np.random.default_rng(seed)
    out = 0.6 * source + 0.002 * rng.standard_normal(len(source)).astype(np.float32)
    shifted = np.zeros_like(out)
    if lag >= 0:
        shifted[lag:] = out[: len(out) - lag]
    else:
        shifted[:lag] = out[-lag:]
    return shifted


def _write(path, mono, rate=RATE, channels=2):
    sf.write(str(path), np.repeat(mono[:, None], channels, axis=1), rate, subtype="FLOAT")
    return path


def _as_json(verdict):
    return json.dumps(dataclasses.asdict(verdict), sort_keys=True)


@pytest.mark.parametrize(("lag", "out_rate", "channels"), [(0, RATE, 2), (219, RATE, 2), (-150, RATE, 1), (0, 48000, 2)])
def test_the_disk_backed_judge_reads_what_the_ram_judge_read(tmp_path, lag, out_rate, channels):
    source = _programme(40.0, abs(lag) + 7)
    output = _render(source, lag, 3)
    if out_rate != RATE:
        output = judge._to_rate(output, RATE, out_rate)
    src = _write(tmp_path / "s.wav", source, channels=channels)
    out = _write(tmp_path / "o.wav", output, out_rate, channels)
    judge_memo.clear()
    on_disk = judge.judge(src, out)
    judge_memo.clear()
    in_ram = judge._judge_on(src, out, np.empty)
    judge_memo.clear()
    assert on_disk.readings
    assert _as_json(on_disk) == _as_json(in_ram)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["o.wav", "s.wav"]


def _broken_reading(*_signals):
    """Fails as a reading would, holding no reference to the signals (a MagicMock would keep its call's arrays)."""
    raise ValueError("broken reading")


def test_a_failed_judge_removes_its_scratch(tmp_path):
    source = _programme(20.0, 1)
    src, out = _write(tmp_path / "s.wav", source), _write(tmp_path / "o.wav", source)
    judge_memo.clear()
    with patch.object(judge, "_verdict_of", _broken_reading), pytest.raises(ValueError, match="broken"):
        judge.judge(src, out)
    judge_memo.clear()
    assert not list(tmp_path.glob(judge.SCRATCH_PREFIX + "*"))


def test_scratch_arrays_are_memory_maps_in_their_folder(tmp_path):
    scratch = judge.Scratch(tmp_path)
    wide = scratch.allocate(10, np.float64)
    narrow = scratch.allocate(5, np.float32)
    assert isinstance(wide, np.memmap)
    assert (wide.dtype, len(wide), narrow.dtype, scratch.count, scratch.allocate(0, np.float32).shape) == (
        np.float64,
        10,
        np.float32,
        2,
        (0,),
    )
    assert scratch.count == 2
    del wide, narrow
    assert sorted(path.name for path in tmp_path.iterdir()) == ["1.f64", "2.f32"]


def test_to_rate_casts_into_the_allocated_array(tmp_path):
    audio = _programme(1.0, 2)
    expected = judge._to_rate(audio, RATE, 48000)
    cast = judge._to_rate(audio, RATE, 48000, judge.Scratch(tmp_path).allocate)
    assert isinstance(cast, np.memmap)
    assert np.array_equal(np.asarray(cast), expected)
    assert judge._to_rate(audio, RATE, RATE) is audio


def _whole_loud_db(mono):
    """`hiss_floor.loud_db` before it was blocked."""
    return float(10.0 * np.log10(auditory.loud_frame_power(np.nan_to_num(np.asarray(mono, dtype=np.float32))[:, np.newaxis])))


@pytest.mark.parametrize("length", [0, 7, 1023, 1024, 4096, 4097, 9000, 50001])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_blocked_loud_level_is_the_whole_file_one(length, dtype):
    rng = np.random.default_rng(length)
    mono = (rng.standard_normal(length) * np.exp(rng.standard_normal(length))).astype(dtype)
    if length > 10:
        mono[3], mono[-2] = np.nan, np.inf
    with patch.object(hiss_floor, "LOUD_BLOCK", 4096):
        blocked = hiss_floor.loud_db(mono)
    assert np.array_equal(np.float64(blocked), np.float64(_whole_loud_db(mono)), equal_nan=True)


def test_loud_frame_power_is_its_two_steps():
    audio = np.random.default_rng(5).standard_normal((5000, 2)).astype(np.float32)
    assert auditory.loud_frame_power(audio) == auditory.loud_mean(auditory.level_frame_powers(audio))
    assert auditory.level_frame_powers(audio).shape == (4,)


@pytest.mark.parametrize("length", [(1 << 20) + 1, (1 << 21) + 517, 3 * (1 << 20) + 1023])
def test_the_blocked_loud_level_matches_at_full_block_size_with_a_partial_tail(length):
    rng = np.random.default_rng(length)
    mono = (rng.standard_normal(length) * np.exp(rng.standard_normal(length))).astype(np.float32)
    whole = (length // auditory.LEVEL_FRAME) * auditory.LEVEL_FRAME
    mono[whole:] = 50.0  # a loud partial tail the whole-file read drops as well
    assert length % auditory.LEVEL_FRAME
    assert hiss_floor.LOUD_BLOCK == 1 << 20
    expected = _whole_loud_db(mono)
    assert hiss_floor.loud_db(mono) == expected
    assert expected == _whole_loud_db(mono[:whole])


def test_loud_frame_power_drops_a_trailing_partial_frame():
    audio = np.ones((3 * auditory.LEVEL_FRAME + 100, 1), dtype=np.float32)
    audio[-100:] = 1000.0
    assert auditory.loud_frame_power(audio) == auditory.loud_frame_power(audio[: 3 * auditory.LEVEL_FRAME])
