"""Pass 1 of the two-pass restoration (`modules/vhs_analysis.py`)."""

import os

import numpy as np
import pytest
import soundfile as sf

from modules import vhs_analysis as va

RATE = 22050


def _speech(seconds, rng):
    t = np.arange(int(seconds * RATE)) / RATE
    envelope = np.maximum(0.0, np.sin(2 * np.pi * 2.5 * t + rng.uniform(0, 6)))
    phase = 2 * np.pi * np.cumsum(150 + 30 * np.sin(2 * np.pi * 0.7 * t)) / RATE
    return 0.15 * envelope * sum(np.sin(k * phase) / k for k in range(1, 10))


def _write(path, mono, channels=2):
    data = np.stack([mono] * channels, axis=1) if channels > 1 else mono
    sf.write(str(path), np.asarray(data, dtype=np.float32), RATE, subtype="FLOAT")
    return path


@pytest.fixture(name="tape")
def _tape(tmp_path):
    rng = np.random.default_rng(3)
    quiet = _speech(8, rng) + 0.001 * rng.standard_normal(8 * RATE)
    noisy = _speech(8, rng) + 0.03 * rng.standard_normal(8 * RATE) + 0.02 * np.sin(2 * np.pi * 60 * np.arange(8 * RATE) / RATE)
    return _write(tmp_path / "tape.wav", np.concatenate([quiet, noisy]))


def test_rows_cover_the_whole_tape_at_the_hop(tape):
    analysis = va.read(tape, hop_s=0.1)
    assert analysis.count == 160
    assert analysis.hop == int(0.1 * RATE)
    assert analysis.channels == 2
    _assert_row_layout(analysis)


def _assert_row_layout(analysis):
    """Every reading is a row, the floor holds one column per band, and rows map to seconds and samples."""
    assert set(analysis.rows) == {"floor_db", "level_db", "hum_db", "hum_hz", "whistle_db", "clicks", "clip", "balance_db", "corr", "route"}
    assert analysis.rows["floor_db"].shape == (160, len(analysis.centres))
    assert analysis.seconds(10) == pytest.approx(1.0, abs=1e-3)
    assert analysis.sample(10) == 10 * analysis.hop


def test_the_hiss_floor_and_the_hum_follow_the_recording(tape):
    rows = va.read(tape).rows
    floor = np.median(rows["floor_db"], axis=1)
    assert np.median(floor[100:]) - np.median(floor[:60]) > 20.0
    assert np.median(rows["hum_db"][100:]) > np.median(rows["hum_db"][:60]) + 6.0
    assert np.median(rows["hum_hz"][100:]) == 60.0


def test_no_false_floor_step_at_a_block_boundary(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    path = _write(tmp_path / "steady.wav", 0.01 * rng.standard_normal(12 * RATE))
    monkeypatch.setattr(va, "BLOCK_S", 4.0)
    floor = np.median(va.read(path).rows["floor_db"], axis=1)
    assert np.ptp(floor[2:-2]) < 3.0


def test_stereo_readings_and_mono(tmp_path):
    rng = np.random.default_rng(1)
    left = 0.1 * rng.standard_normal(3 * RATE)
    stereo = np.stack([left, 0.5 * left], axis=1).astype(np.float32)
    sf.write(str(tmp_path / "s.wav"), stereo, RATE, subtype="FLOAT")
    rows = va.read(tmp_path / "s.wav").rows
    assert np.median(rows["balance_db"]) == pytest.approx(6.02, abs=0.05)
    assert np.median(rows["corr"]) == pytest.approx(1.0, abs=1e-3)
    mono = va.read(_write(tmp_path / "m.wav", left, channels=1))
    assert mono.channels == 1
    assert np.all(mono.rows["balance_db"] == 0.0)
    assert np.all(mono.rows["corr"] == 1.0)


def test_clicks_and_clipping_are_counted(tmp_path):
    rng = np.random.default_rng(2)
    data = 0.002 * rng.standard_normal(4 * RATE)
    data[RATE::2205] += 0.8
    data[slice(3 * RATE, 3 * RATE + 2000)] = np.clip(np.sin(np.arange(2000) / 3.0) * 2.0, -1.0, 1.0)
    rows = va.read(_write(tmp_path / "c.wav", data)).rows
    assert rows["clicks"][10:30].sum() >= 15
    assert rows["clip"][30:33].max() > 0.1
    assert rows["clip"][:10].max() == 0.0


def test_a_tape_shorter_than_a_hop_has_no_rows(tmp_path):
    analysis = va.read(_write(tmp_path / "tiny.wav", np.zeros(100)))
    assert analysis.count == 0
    assert analysis.rows == {}


def test_analyse_caches_by_key_and_reads_again_when_the_version_changes(tape, tmp_path, monkeypatch):
    first = va.analyse(tape, tmp_path)
    assert (tmp_path / va.CACHE_NAME).is_file()
    monkeypatch.setattr(va, "read", lambda *_a, **_k: pytest.fail("the cache was not used"))
    again = va.analyse(tape, tmp_path)
    np.testing.assert_array_equal(again.rows["floor_db"], first.rows["floor_db"])
    assert (again.rate, again.hop, again.channels) == (first.rate, first.hop, first.channels)
    monkeypatch.setattr(va, "ANALYSIS_VERSION", 99)
    monkeypatch.setattr(va, "read", lambda *_a, **_k: va.Analysis(RATE, 2205, 2, np.zeros(0), {}))
    assert va.analyse(tape, tmp_path).count == 0


@pytest.mark.parametrize("seconds,step_ns", [(2, 0), (16, 2_000_000_000), (16, 500_000_000)])
def test_analyse_reads_again_when_the_source_changes(tape, tmp_path, seconds, step_ns):
    """Change size and timestamp independently, keeping the analysis version fixed."""
    whole_second = tape.stat().st_mtime_ns // 10**9 * 10**9
    os.utime(tape, ns=(whole_second, whole_second))
    first = va.analyse(tape, tmp_path)
    stamp = tape.stat()
    _write(tape, np.zeros(seconds * RATE))
    os.utime(tape, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + step_ns))
    again = va.analyse(tape, tmp_path)
    assert again.count == seconds * 10
    assert not np.array_equal(first.rows["level_db"], again.rows["level_db"])


def test_a_broken_cache_is_read_again(tape, tmp_path):
    (tmp_path / va.CACHE_NAME).write_bytes(b"not a cache")
    assert va.analyse(tape, tmp_path).count == 160
    assert va._load_cached(tmp_path / "absent.npz", "k") is None


def test_short_spans_read_neutral_values():
    assert va._whistle(np.zeros(100), RATE) == 0.0
    assert va._route(np.zeros(100), RATE) == 0.0
    assert va._click_rows(np.zeros(10), RATE, 5, 2).tolist() == [0.0, 0.0]
    assert va._span_values(np.zeros(0), RATE, 10, 0, lambda span: 1.0).shape == (0, 1)
    values = np.array([[1.0], [2.0], [3.0]])
    np.testing.assert_array_equal(va._fill_empty(values, np.array([False, True, False])), [[2.0], [2.0], [2.0]])
    np.testing.assert_array_equal(va._fill_empty(values, np.array([False, False, False])), values)
