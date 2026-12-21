"""Verified repair: key off identity, cache, keep-best escalation, skip double repair, unmask, presets."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from modules import config as cfg
from modules import two_pass_maps, two_pass_presets, verified_attempts, verified_repair
from modules.ear import defect_residual

RATE = 8000


def _write(path, audio):
    sf.write(str(path), audio, RATE, subtype="FLOAT")
    return path


def _programme(seconds=1.0):
    time = np.arange(int(seconds * RATE)) / RATE
    mono = 0.2 * np.sin(2.0 * np.pi * 220.0 * time)
    return np.column_stack([mono, mono]).astype(np.float32)


def _clicked():
    audio = _programme()
    start = 2000
    stop = start + 5
    audio[start:stop] += np.array([0.7, -0.45, 0.25, -0.12, 0.05], dtype=np.float32)[:, None]
    event = {"type": "click", "start": start, "end": stop, "channel": None, "severity": 30.0, "meta": {}}
    return audio, event


def _map(event):
    return {"version": 2, "sample_rate": RATE, "events": [event]}


def test_unchanged_marker_requires_same_rate_and_evidence(tmp_path, monkeypatch):
    source = _write(tmp_path / "source.wav", _programme())
    event = {"type": "dropout", "start": 2000, "end": 2160, "channel": None, "meta": {}}
    original = _map(event)
    shifted = dict(original, sample_rate=RATE // 2)
    revised = _map(dict(event, meta={"audible": True}))
    calls = []

    def unchanged(path, folder, document, target):
        calls.append(document)
        return path

    monkeypatch.setattr(verified_repair, "repair_file", unchanged)
    for document in (original, shifted, revised, dict(reversed(original.items()))):
        assert verified_repair.cached_repair(source, {"defect_map": document}, tmp_path) == source
    assert calls == [original, shifted, revised]


@pytest.mark.parametrize("extra, expected", [(0, "WAV"), (1, "RF64")])
def test_float_container_boundary(tmp_path, monkeypatch, extra, expected):
    audio = _programme()
    path = tmp_path / "result.wav"
    monkeypatch.setattr(verified_repair, "WAV_PAYLOAD_LIMIT", audio.nbytes - extra)
    verified_repair._write(path, audio, RATE)
    assert sf.info(path).format == expected
    assert sf.info(path).subtype == "FLOAT"
    np.testing.assert_array_equal(sf.read(path, dtype="float32")[0], audio)


def test_short_write_is_never_published(tmp_path, monkeypatch):
    write = sf.write

    def truncated(path, audio, rate, **kwargs):
        write(path, audio[:-1], rate, **kwargs)

    monkeypatch.setattr(sf, "write", truncated)
    path = tmp_path / "result.wav"
    with pytest.raises(OSError, match="7999 frames, expected 8000"):
        verified_repair._write(path, _programme(), RATE)
    assert not path.exists()


def test_the_key_defaults_off_and_planned_presets_set_it():
    assert (cfg.CONFIG["two_pass_verified_repair"], cfg.TWO_PASS_VERIFIED_REPAIR) == (False, False)
    presets = two_pass_presets.DEFAULT_PRESETS
    assert presets["planned_apl"]["overrides"]["two_pass_verified_repair"] is True
    assert presets["planned_cathar"]["overrides"]["two_pass_verified_repair"] is True


def test_key_off_leaves_the_preconditioned_source_and_the_engine_output(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_VERIFIED_REPAIR", False)
    source = _write(tmp_path / "clean.wav", _programme())
    strategy = {"defect_map": _map(_clicked()[1])}
    repaired, marked = verified_repair.after_precondition(source, strategy, tmp_path / "planned")
    assert repaired is source and marked is strategy
    assert verified_repair.after_engine(source, strategy, tmp_path / "planned") is source
    assert not verified_repair.skip_engine_repairs(strategy)


def test_the_incumbent_folder_is_never_changed(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_VERIFIED_REPAIR", True)
    audio, event = _clicked()
    source = _write(tmp_path / "clean.wav", audio)
    strategy = {"defect_map": _map(event)}
    folder = tmp_path / "incumbent"
    repaired, marked = verified_repair.after_precondition(source, strategy, folder)
    assert repaired is source and marked is strategy
    assert verified_repair.after_engine(source, strategy, folder) is source


def test_a_click_is_repaired_and_untouched_samples_stay_identical():
    audio, event = _clicked()
    repaired, kept = verified_repair.repair_array(audio, RATE, _map(event))
    assert kept == 1
    fade = 40
    mask = np.zeros(len(audio), dtype=bool)
    lo, hi = max(0, event["start"] - fade), event["end"] + fade
    mask[lo:hi] = True
    assert np.array_equal(audio[~mask], repaired[~mask])
    offset = verified_repair._offset_db(audio)
    assert defect_residual.event_excess(repaired.mean(axis=1), event, RATE, offset) <= 0.0


def test_a_false_click_that_does_not_improve_consistency_is_left_alone():
    audio = _programme()
    event = {"type": "click", "start": 2000, "end": 2001, "channel": None, "severity": 10.5, "meta": {}}
    repaired, kept = verified_repair.repair_array(audio, RATE, _map(event))
    assert kept == 0
    assert np.array_equal(audio, repaired)


def test_a_low_ar_click_is_refused_even_when_a_fade_clears_the_ear():
    from modules import verified_consistency

    audio = _programme()
    event = {"type": "click", "start": 2000, "end": 2001, "channel": None, "severity": 10.5, "meta": {}}
    assert verified_consistency._ar_mismatch(audio, event, RATE) < verified_consistency.CLICK_AR_FLOOR
    faded = np.array(audio, copy=True)
    faded[2000] = 0.5 * (audio[1999] + audio[2001])
    assert not verified_consistency.repair_ok(audio, faded, event, RATE)


def test_a_clip_join_less_consistent_than_the_span_is_not_kept():
    audio = _programme()
    start, stop = 2000, 2010
    audio[start:stop] = 0.6
    event = {"type": "clip", "start": start, "end": stop, "channel": None, "severity": 3.0, "meta": {}}
    original = np.array(audio, copy=True)
    worse = np.array(audio, copy=True)
    worse[start:stop] = 0.9
    span = (start, stop)
    held = verified_repair._accept_join(original, worse, event, span, RATE, 0.0, None, None)
    assert held is None


def test_no_attempt_better_than_the_original_keeps_the_original():
    audio = _programme()
    event = {"type": "click", "start": 2000, "end": 2005, "channel": None, "severity": 1.0, "meta": {}}
    repaired, kept = verified_repair.repair_array(audio, RATE, _map(event))
    assert kept == 0
    assert np.array_equal(audio, repaired)


def test_escalation_keeps_the_lowest_residual_attempt():
    audio, event = _clicked()
    attempts = verified_attempts.attempts(audio, event, RATE)
    assert attempts
    repaired, kept = verified_repair.repair_array(audio, RATE, _map(event))
    offset = verified_repair._offset_db(audio)
    held = defect_residual.event_excess(audio.mean(axis=1), event, RATE, offset)
    best = defect_residual.event_excess(repaired.mean(axis=1), event, RATE, offset)
    assert kept == 1 and best < held


def test_the_cache_computes_the_repaired_source_once(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_VERIFIED_REPAIR", True)
    audio, event = _clicked()
    source = _write(tmp_path / "clean.wav", audio)
    strategy = {"defect_map": _map(event)}
    cache = tmp_path / "verified_repair"
    first = verified_repair.cached_repair(source, strategy, cache)
    stamp = Path(first).stat().st_mtime_ns
    second = verified_repair.cached_repair(source, strategy, cache)
    assert Path(first) == Path(second)
    assert Path(second).stat().st_mtime_ns == stamp


def test_planned_candidates_share_the_parent_cache_folder(tmp_path):
    folder = tmp_path / "region_planned_apl"
    assert verified_repair._cache_dir(folder) == tmp_path / "verified_repair"


def test_after_precondition_marks_the_strategy_so_engine_repairs_are_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_VERIFIED_REPAIR", True)
    audio, event = _clicked()
    source = _write(tmp_path / "clean.wav", audio)
    strategy = {"defect_map": _map(event)}
    _repaired, marked = verified_repair.after_precondition(source, strategy, tmp_path / "region_planned_apl")
    assert marked[verified_repair.DONE_KEY] is True
    assert verified_repair.skip_engine_repairs(marked)


def test_an_unmasked_event_is_repaired_once_more_on_the_engine_output(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_VERIFIED_REPAIR", True)
    audio, event = _clicked()
    output = _write(tmp_path / "out.wav", audio)
    strategy = {"defect_map": _map(event), verified_repair.DONE_KEY: True}
    repaired = verified_repair.after_engine(output, strategy, tmp_path / "region_planned_apl")
    assert Path(repaired) != Path(output)
    wave, _rate = sf.read(str(repaired), dtype="float32", always_2d=True)
    offset = verified_repair._offset_db(audio)
    assert defect_residual.event_excess(wave.mean(axis=1), event, RATE, offset) <= 0.0


def test_a_click_on_a_clip_span_is_left_for_the_clip_repair():
    audio = _programme()
    click = {"type": "click", "start": 2000, "end": 2001, "channel": None, "severity": 30.0, "meta": {}}
    clip = {"type": "clip", "start": 2000, "end": 2018, "channel": None, "severity": 3.0, "meta": {}}
    held = verified_repair._ready({"version": 2, "sample_rate": RATE, "events": [click, clip]}, RATE, len(audio))
    assert [event["type"] for event in held] == ["clip"]


def test_a_widened_leftover_is_restored_from_the_original_span():
    original = _programme()
    audio = np.array(original, copy=True)
    audio[2000:2004] = 0.0
    before = [{"type": "click", "start": 2000, "end": 2004}]
    after = [{"type": "click", "start": 1996, "end": 2008}]
    verified_repair._restore_widened(original, audio, before, after)
    assert np.array_equal(audio[1996:2008], original[1996:2008])


def test_verified_repair_asks_pass_one_for_the_map(monkeypatch):
    monkeypatch.setattr(cfg, "TWO_PASS_VERIFIED_REPAIR", True)
    assert two_pass_maps._keys_want_map()
    assert "hum" in two_pass_maps.map_kinds()
    assert "click" in two_pass_maps.whole_kinds()


def test_non_daemon_worker_does_not_spawn_nested_pool(monkeypatch):
    process = verified_repair.multiprocessing
    monkeypatch.setattr(process, "parent_process", lambda: None)
    assert verified_repair._parallel_ok(verified_repair.PARALLEL_MIN)
    monkeypatch.setattr(process, "parent_process", object)
    assert not verified_repair._parallel_ok(verified_repair.PARALLEL_MIN)


def test_copy_envelope_preserves_strided_channel_and_partial_batch():
    audio = np.random.default_rng(42).normal(size=(150003, 2)).astype(np.float32)
    expected = np.abs(audio[:150000, 1].astype(np.float64).reshape(-1, 50)).mean(axis=1)
    np.testing.assert_array_equal(verified_repair.verified_copy._envelope(audio[:, 1], 50), expected)
