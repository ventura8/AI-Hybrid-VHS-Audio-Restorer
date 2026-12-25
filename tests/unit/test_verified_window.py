"""Windowed verified repair: whole-tape identity, concurrent cache, failure leaves no partial."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from modules import verified_cache, verified_repair, verified_settle, verified_window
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


@pytest.mark.parametrize("damaged", [True, False])
def test_two_callers_compute_the_cached_repair_once(tmp_path, monkeypatch, damaged):
    audio, event = _clicked()
    if not damaged:
        audio = _programme()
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
    assert calls["n"] == 1
    _check_cached_paths(paths, source, damaged)


def _check_cached_paths(paths, source, damaged):
    assert paths[0] == paths[1]
    assert (paths[0] != source) == damaged
    assert Path(paths[0]).is_file()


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


def test_cache_retries_after_memory_pressure(tmp_path):
    target = tmp_path / "entry.wav"

    def exhausted():
        raise MemoryError("allocation failed")

    with pytest.raises(MemoryError, match="allocation failed"):
        verified_cache.once(target, exhausted)
    assert not target.exists()
    assert not target.with_suffix(".wav.fail").exists()

    def retry():
        target.touch()
        return target

    assert verified_cache.once(target, retry) == target
    assert target.is_file()


def test_the_wait_for_a_long_repair_has_no_limit_of_its_own(tmp_path, monkeypatch):
    """A repair past an hour cost the waiting engine its render; `child_timeout` is the bound on a hang."""
    limits, lock = [], verified_cache.FileLock

    def recorded(*args, **kwargs):
        made = lock(*args, **kwargs)
        limits.append(made.timeout)
        return made

    monkeypatch.setattr(verified_cache, "FileLock", recorded)
    target = tmp_path / "entry.wav"
    assert verified_cache.once(target, lambda: target) == target
    assert limits == [-1]


def test_cache_ignores_legacy_failure_on_resume(tmp_path):
    target = tmp_path / "entry.wav"
    target.with_suffix(".wav.fail").write_text("MemoryError: allocation failed", encoding="utf-8")
    source = tmp_path / "source.wav"
    source.touch()
    assert verified_cache.once(target, lambda: source, unchanged=source) == source
    assert target.with_suffix(".unchanged").is_file()


def test_once_publishes_the_produced_file(tmp_path):
    target = tmp_path / "entry.wav"

    def produce():
        target.write_bytes(b"RIFF")
        return target

    assert verified_cache.once(target, produce) == target
    assert target.read_bytes() == b"RIFF"


def test_hold_only_claims_clicks_on_its_channel():
    clip = {"type": "clip", "channel": 0, "start": 1000, "end": 1010}
    left = {"type": "click", "channel": 0, "start": 1004, "end": 1006}
    right = {**left, "channel": 1}
    gap = {**clip, "type": "dropout", "channel": None}
    assert verified_repair._free_clicks([clip, left, right]) == [clip, right]
    assert verified_repair._free_clicks([gap, left, right]) == [gap]


def test_distant_stereo_maximum_does_not_hide_left_clip():
    audio = np.zeros((48000, 2), dtype=np.float32)
    audio[1000:1010, 0] = 0.6
    audio[-1] = (0.50, 1.00)
    clip = {"type": "clip", "channel": 0, "start": 1000, "end": 1010}
    peaks = verified_repair._clip_peaks(audio, [clip, {**clip, "channel": None}])
    assert peaks[None] == (0.75, 0.0)
    assert verified_repair._audible(audio, clip, 48000, 100, peaks)
    job = verified_repair._job(audio, clip, None, 48000, 100, peaks)
    assert job[-1] == pytest.approx((0.6, 0.0))


def test_shared_dropout_keeps_opposed_channel_power():
    audio = np.tile([0.1, -0.098], (49920, 1))
    audio[::2] *= -1
    gap = {"type": "dropout", "channel": None, "start": 24000, "end": 25920}
    audio[24000:25920] = 0.001
    assert verified_repair._score(audio, gap, 48000, 100) == pytest.approx(19.91, abs=0.01)


def test_wave_queries_stay_local(monkeypatch):
    checks = []
    original = verified_window.overlaps

    def counted(first, second):
        checks.append(first)
        return original(first, second)

    monkeypatch.setattr(verified_window, "overlaps", counted)
    windows = [(i, i + 4096) for i in range(0, 4096 * 2000, 4096)]
    assert verified_window.waves(windows) == [list(range(2000))]
    assert not checks


def test_wave_chain_preserves_earlier_writes():
    windows = [(0, 8192), (6144, 14336), (12288, 20480)]
    assert verified_window.waves(windows) == [[0], [1], [2]]
    assert verified_window.waves(windows[1:]) == [[0], [1]]


def test_wave_dependencies_allow_touching_siblings():
    assert verified_window.waves([(5000, 9000), (0, 6000), (0, 5000), (5000, 6000)]) == [[0], [1], [2, 3]]


def test_span_index_returns_each_intersection_once():
    spans = verified_window.SpanIndex()
    spans.add(10, 9000, "long")
    spans.add(9000, 10000, "next")
    assert list(spans.hits(2048, 9000)) == ["long"]
    assert list(spans.hits(9000, 9001)) == ["next"]


def test_lost_click_does_not_cancel_a_new_peak(monkeypatch):
    def detected(signal, *_args):
        return [{"start": i, "end": i + 1, "meta": {"peak": i, "audible": True}} for i in np.flatnonzero(signal)]

    monkeypatch.setattr(verified_settle.defect_impulses, "click_events", detected)
    before = np.zeros((100, 2))
    before[[10, 20]] = 1
    after = np.zeros_like(before)
    after[[20, 70, 90]] = 1
    track = verified_settle._track(before, [{"start": 90, "end": 91}], RATE, 100)
    assert verified_settle._look(track, after).runs == [(70, 71)]


def test_widen_and_edge_retries_preserve_other_channel_repairs():
    original = _programme()
    repaired = original.copy()
    repaired[999:1011] += 0.1
    other = repaired[:, 0].copy()
    click = {"type": "click", "start": 1001, "end": 1004, "channel": 1}
    wide = {**click, "start": 1000, "end": 1005}
    verified_repair._restore_widened(original, repaired, [click], [wide])
    assert np.array_equal(repaired[:, 0], other)
    retry = verified_settle._post_clicks(repaired, [click])
    assert np.array_equal(retry[:, 0], other)
    clip = {**click, "type": "clip", "end": 1010}
    faded = verified_settle._fade_clips(original, retry, [clip], 2)
    assert np.array_equal(faded[:, 0], other)


def test_click_matching_uses_each_overlapping_detection_once():
    assert verified_settle._unmatched([(5, 9)], [(6, 8)]) == 0
    assert verified_settle._unmatched([(5, 9)], [(5, 6), (7, 9)]) == 1
    assert verified_settle._unmatched([(5, 9)], [(9, 10)]) == 1
    assert verified_settle._unmatched([(5, 9), (12, 14)], [(2, 4), (13, 16)]) == 1
