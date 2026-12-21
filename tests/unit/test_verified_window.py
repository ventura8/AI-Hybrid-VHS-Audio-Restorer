"""Windowed verified repair: whole-tape identity, concurrent cache, failure leaves no partial."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from modules import verified_cache, verified_repair, verified_window
from modules.ear import defect_excess

RATE = 8000


def _programme(seconds=1.0):
    time = np.arange(int(seconds * RATE)) / RATE
    mono = 0.2 * np.sin(2.0 * np.pi * 220.0 * time)
    return np.column_stack([mono, mono]).astype(np.float32)


def _clicked(seconds=1.0, start=2000):
    audio = _programme(seconds)
    stop = start + 5
    audio[start:stop] += np.array([0.7, -0.45, 0.25, -0.12, 0.05], dtype=np.float32)[:, None]
    event = {"type": "click", "start": start, "end": stop, "channel": None, "severity": 30.0, "meta": {}}
    return audio, event


def _map(event):
    return {"version": 2, "sample_rate": RATE, "events": [event]}


def _write(path, audio):
    sf.write(str(path), audio, RATE, subtype="FLOAT")
    return path


def test_windowed_score_matches_the_whole_tape_on_a_long_click():
    audio, event = _clicked(seconds=20.0, start=50000)
    offset = verified_repair._offset_db(audio)
    window = verified_window.bounds(event, RATE, len(audio))
    local = verified_window.remap(event, window[0])
    extracted = verified_window.extract(audio, window)
    peaks = verified_repair._peaks(audio)
    whole = defect_excess.event_excess(audio.mean(axis=1), event, RATE, offset)
    scored = verified_repair._score(extracted, local, RATE, offset, (window[0], peaks))
    assert window != (0, len(audio))
    assert scored == whole


def test_windowed_repair_matches_whole_tape_repair_on_a_long_click(monkeypatch):
    audio, event = _clicked(seconds=20.0, start=50000)
    windowed, kept_w = verified_repair.repair_array(audio, RATE, _map(event))
    monkeypatch.setattr(verified_window, "bounds", lambda _event, _rate, length: (0, length))
    whole, kept_h = verified_repair.repair_array(audio, RATE, _map(event))
    assert kept_w == kept_h == 1
    assert np.array_equal(windowed, whole)


def test_two_callers_compute_the_cached_repair_once(tmp_path, monkeypatch):
    audio, event = _clicked()
    source = _write(tmp_path / "clean.wav", audio)
    strategy = {"defect_map": _map(event)}
    cache = tmp_path / "verified_repair"
    calls = {"n": 0}
    original = verified_repair.repair_file

    def counted(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(verified_repair, "repair_file", counted)
    with ThreadPoolExecutor(max_workers=2) as pool:
        paths = list(pool.map(lambda _i: verified_repair.cached_repair(source, strategy, cache), range(2)))
    assert paths[0] == paths[1]
    assert Path(paths[0]).is_file()
    assert calls["n"] == 1


def test_a_failed_cache_leaves_no_partial_and_reaches_the_waiter(tmp_path, monkeypatch):
    audio, event = _clicked()
    source = _write(tmp_path / "clean.wav", audio)
    strategy = {"defect_map": _map(event)}
    cache = tmp_path / "verified_repair"

    def boom(*_args, **_kwargs):
        raise RuntimeError("repair failed")

    monkeypatch.setattr(verified_repair, "repair_file", boom)
    with pytest.raises(RuntimeError, match="repair failed"):
        verified_repair.cached_repair(source, strategy, cache)
    wavs = list(cache.glob("*.wav"))
    partials = list(cache.glob("*.partial*")) + list(cache.glob("*tmp*"))
    assert wavs == []
    assert partials == []
    with pytest.raises(RuntimeError):
        verified_repair.cached_repair(source, strategy, cache)


def test_once_publishes_the_produced_file(tmp_path):
    target = tmp_path / "entry.wav"

    def produce():
        target.write_bytes(b"RIFF")
        return target

    assert verified_cache.once(target, produce) == target
    assert target.read_bytes() == b"RIFF"
