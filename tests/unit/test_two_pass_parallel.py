"""Pass 2 parallel schedule: serial and parallel keep the same samples; failures match the serial path."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from modules import memory_guard, two_pass, two_pass_concurrency, two_pass_maps, two_pass_parallel
from modules import two_pass_switch as switch
from modules.ear import judge, judge_memo
from tests.unit.test_two_pass import RATE, _wav
from tests.unit.two_pass_parallel_helpers import APL, CATHAR, region_wavs, run_tape, samples, tape


def test_serial_and_parallel_region_renders_match(tmp_path, monkeypatch):
    serial = run_tape(tmp_path / "serial", monkeypatch, False)
    parallel = run_tape(tmp_path / "parallel", monkeypatch, True)
    left = serial / "two_pass" / "incumbent" / f"{APL}.wav"
    right = parallel / "two_pass" / "incumbent" / f"{APL}.wav"
    assert np.array_equal(samples(left), samples(right))
    serial_regions, parallel_regions = region_wavs(serial), region_wavs(parallel)
    assert serial_regions.keys() == parallel_regions.keys()
    assert all(np.array_equal(serial_regions[name], parallel_regions[name]) for name in serial_regions)


def test_cathar_incumbent_serial_and_parallel_match(tmp_path, monkeypatch):
    serial = run_tape(tmp_path / "serial", monkeypatch, False, CATHAR)
    parallel = run_tape(tmp_path / "parallel", monkeypatch, True, CATHAR)
    left = serial / "two_pass" / "incumbent" / f"{CATHAR}.wav"
    right = parallel / "two_pass" / "incumbent" / f"{CATHAR}.wav"
    assert np.array_equal(samples(left), samples(right))
    assert region_wavs(serial).keys() == region_wavs(parallel).keys()


def test_guards_refuse_overlap_and_keep_samples(tmp_path, monkeypatch):
    serial = run_tape(tmp_path / "serial", monkeypatch, False)
    monkeypatch.setattr(two_pass_concurrency, "ram_fits", lambda _need: False)
    refused = run_tape(tmp_path / "refused", monkeypatch, True)
    left = serial / "two_pass" / "incumbent" / f"{APL}.wav"
    right = refused / "two_pass" / "incumbent" / f"{APL}.wav"
    assert np.array_equal(samples(left), samples(right))


def test_skip_reuses_the_incumbent_samples(tmp_path, monkeypatch):
    original = tape(tmp_path, monkeypatch)
    document = {"version": 2, "sample_rate": RATE, "events": []}
    (tmp_path / "defect_map.json").write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_PARALLEL", False)
    monkeypatch.setattr(switch.cfg, "TWO_PASS_REGION_CANDIDATES", ["idle_apl"])
    preset = {"engine": APL, "overrides": {"two_pass_whole_repair": True}}
    monkeypatch.setitem(switch.cfg.TWO_PASS_PRESETS, "idle_apl", preset)
    monkeypatch.setattr(two_pass.cfg, "CONFIG", {**two_pass.cfg.CONFIG, "two_pass_whole_repair": False})
    assert two_pass.run("auto", tmp_path, original, tmp_path / "v.mkv", tmp_path / "out.mkv", 8.0) is True
    incumbent = tmp_path / "two_pass" / "incumbent" / f"{APL}.wav"
    assert not (tmp_path / "two_pass" / "region_idle_apl").exists()
    assert incumbent.is_file()


def test_worker_sees_the_submitters_overrides():
    seen = []

    def task():
        seen.append(two_pass_maps._OVERRIDES.get())

    with ThreadPoolExecutor(max_workers=1) as pool:
        with two_pass_maps.overriding({"cathar_alpha": 1.5}):
            two_pass_parallel.submit_cathar(pool, task).result()
    assert seen == [{"cathar_alpha": 1.5}]


def test_a_recoverable_region_failure_is_left_out(tmp_path, monkeypatch):
    original = tape(tmp_path, monkeypatch)

    def boom(source, folder, engine, strategy, duration=None):
        if engine == CATHAR and "region_" in str(folder):
            raise RuntimeError("cathar region failed")
        Path(folder).mkdir(parents=True, exist_ok=True)
        return _wav(Path(folder) / f"{engine}.wav", np.zeros(8 * RATE))

    monkeypatch.setattr(two_pass, "render", boom)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_PARALLEL", True)
    monkeypatch.setattr(two_pass_parallel.cfg, "TWO_PASS_PARALLEL", True)
    assert two_pass.run("auto", tmp_path, original, tmp_path / "v.mkv", tmp_path / "out.mkv", 8.0) is True
    groups = json.loads((tmp_path / "two_pass" / "groups.json").read_text(encoding="utf-8"))
    assert all(group["engine"] == "incumbent" for group in groups)


def test_an_out_of_memory_on_the_worker_fails_the_file(tmp_path, monkeypatch):
    original = tape(tmp_path, monkeypatch)

    def boom(source, folder, engine, strategy, duration=None):
        if engine == CATHAR:
            raise MemoryError("out of memory")
        Path(folder).mkdir(parents=True, exist_ok=True)
        return _wav(Path(folder) / f"{engine}.wav", np.zeros(8 * RATE))

    monkeypatch.setattr(two_pass, "render", boom)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_PARALLEL", True)
    monkeypatch.setattr(two_pass_parallel.cfg, "TWO_PASS_PARALLEL", True)
    with pytest.raises(MemoryError):
        two_pass.run("auto", tmp_path, original, tmp_path / "v.mkv", tmp_path / "out.mkv", 8.0)
    assert memory_guard.is_out_of_memory(MemoryError("out of memory"))


def test_judge_named_keeps_name_order(monkeypatch, tmp_path):
    seen = []

    def fake(_source, path):
        seen.append((Path(path).name, threading.current_thread().name))
        return judge.Verdict({"hiss_prog_excess_db.output.median": 1.0}, [], 1.0, 0.1)

    monkeypatch.setattr(judge, "judge", fake)
    monkeypatch.setattr(two_pass_parallel, "judge_workers", lambda: 2)
    files = {name: _wav(tmp_path / f"{name}.wav", np.full(8, level)) for name, level in (("incumbent", 0.1), ("cathar", 0.2))}
    verdicts = two_pass_parallel.judge_named("src.wav", files, ["incumbent", "cathar"])
    assert list(verdicts) == ["incumbent", "cathar"]
    assert {name for name, _thread in seen} == {"incumbent.wav", "cathar.wav"}


def test_source_mono_is_read_once(tmp_path, monkeypatch):
    wav = _wav(tmp_path / "s.wav", np.zeros(32))
    calls = []
    real = judge._mono

    def counted(path, allocate=np.empty):
        calls.append(str(path))
        return real(path, allocate)

    judge_memo.clear()
    monkeypatch.setattr(judge, "_mono", counted)
    first = judge._source_mono(wav, np.empty)
    second = judge._source_mono(wav, np.empty)
    judge_memo.clear()
    assert len(calls) == 1
    np.testing.assert_array_equal(first[0], second[0])


def test_scan_share_matches_a_fresh_scan(tmp_path, monkeypatch):
    from modules import two_pass_stage_share as share

    calls = []
    monkeypatch.setattr(two_pass, "_scan", lambda *_a: calls.append(1) or {"mode": APL, "nested": (1, 2)})
    source = _wav(tmp_path / "o.wav", np.zeros(16))
    two_pass._SCAN_MEMO.clear()
    with share.job(tmp_path):
        first = two_pass._memo_scan(source, APL)
        two_pass._SCAN_MEMO.clear()
        second = two_pass._memo_scan(source, APL)
    assert first == second == {"mode": APL, "nested": [1, 2]}
    assert calls == [1]
