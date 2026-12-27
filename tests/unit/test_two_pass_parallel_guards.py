"""Pass 2 parallel guards: RAM, VRAM, worker failures, and the serial judge path."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from modules import batch_jobs, memory_guard, two_pass_concurrency, two_pass_parallel, two_pass_switch
from modules.ear import judge

APL, CATHAR = "auto_pure_linear", "cathar"


def _wav(path, frames=8000, rate=8000):
    sf.write(str(path), np.zeros(frames, dtype=np.float32), rate, subtype="FLOAT")
    return path


def test_enabled_follows_the_switch(monkeypatch):
    monkeypatch.setattr(two_pass_parallel.cfg, "TWO_PASS_PARALLEL", False)
    assert two_pass_parallel.enabled() is False
    monkeypatch.setattr(two_pass_parallel.cfg, "TWO_PASS_PARALLEL", True)
    assert two_pass_parallel.enabled() is True


def test_beside_ok_refuses_when_the_switch_or_ram_is_off(monkeypatch):
    monkeypatch.setattr(two_pass_parallel.cfg, "TWO_PASS_PARALLEL", False)
    assert two_pass_parallel.beside_ok(8.0, CATHAR) is False
    monkeypatch.setattr(two_pass_parallel.cfg, "TWO_PASS_PARALLEL", True)
    monkeypatch.setattr(two_pass_concurrency, "ram_fits", lambda _need: False)
    assert two_pass_parallel.beside_ok(8.0, CATHAR) is False


def test_beside_ok_asks_cathar_and_apl_guards(monkeypatch):
    monkeypatch.setattr(two_pass_parallel.cfg, "TWO_PASS_PARALLEL", True)
    monkeypatch.setattr(two_pass_concurrency, "ram_fits", lambda _need: True)
    monkeypatch.setattr(two_pass_concurrency, "runs_beside", lambda *_a: False)
    monkeypatch.setattr(two_pass_parallel, "_vram_fits", lambda _jobs: True)
    assert two_pass_parallel.beside_ok(8.0, CATHAR) is False
    monkeypatch.setattr(two_pass_parallel, "_vram_fits", lambda _jobs: False)
    assert two_pass_parallel.beside_ok(8.0, APL) is False


def test_need_gb_reads_each_engine(monkeypatch):
    monkeypatch.setattr(batch_jobs, "total_ram_gb", lambda: 64.0)
    monkeypatch.setattr(two_pass_concurrency, "cathar_render_need_gb", lambda seconds, total: seconds + total)
    monkeypatch.setattr(batch_jobs, "apl_render_peak_gb", lambda seconds, total: seconds * total)
    assert two_pass_parallel.need_gb(2.0, CATHAR) == 66.0
    assert two_pass_parallel.need_gb(2.0, APL) == 128.0


@pytest.mark.parametrize(("total", "fits"), [(0.0, True), (8.0, True), (7.0, False)])
def test_vram_fits_the_gpu_budget(monkeypatch, total, fits):
    monkeypatch.setattr(batch_jobs, "gpu_memory_gb", lambda _hardware: total)
    assert two_pass_parallel._vram_fits(1) is fits


def test_run_copied_runs_the_task():
    assert two_pass_parallel.run_copied(lambda: 7) == 7


def test_seconds_uses_duration_or_the_wav(tmp_path):
    wav = _wav(tmp_path / "t.wav", frames=16000, rate=8000)
    assert two_pass_parallel._seconds(wav, 3.5) == 3.5
    assert two_pass_parallel._seconds(wav, None) == 2.0


def test_judge_workers_follow_free_ram(monkeypatch):
    monkeypatch.setattr(two_pass_parallel.cfg, "TWO_PASS_PARALLEL", False)
    assert two_pass_parallel.judge_workers() == 1
    monkeypatch.setattr(two_pass_parallel.cfg, "TWO_PASS_PARALLEL", True)
    monkeypatch.setattr(two_pass_concurrency, "ram_fits", lambda need: need <= 1.0)
    assert two_pass_parallel.judge_workers() == 1
    monkeypatch.setattr(two_pass_concurrency, "ram_fits", lambda _need: True)
    assert two_pass_parallel.judge_workers() == two_pass_parallel.JUDGE_CAP


def test_judge_named_stays_serial_for_one_worker_or_one_name(monkeypatch, tmp_path):
    seen = []

    def fake(_source, path):
        seen.append(Path(path).name)
        return judge.Verdict({"hiss_prog_excess_db.output.median": 1.0}, [], 1.0, 0.1)

    monkeypatch.setattr(judge, "judge", fake)
    monkeypatch.setattr(two_pass_parallel, "judge_workers", lambda: 1)
    files = {name: tmp_path / f"{name}.wav" for name in ("incumbent", "cathar")}
    for name, path in files.items():
        path.write_text(name, encoding="utf-8")
    assert list(two_pass_parallel.judge_named("src.wav", files, ["incumbent", "cathar"])) == ["incumbent", "cathar"]
    monkeypatch.setattr(two_pass_parallel, "judge_workers", lambda: 2)
    assert (list(two_pass_parallel.judge_named("src.wav", files, ["cathar"])), seen) == (
        ["cathar"],
        ["incumbent.wav", "cathar.wav", "cathar.wav"],
    )


def test_a_recoverable_worker_failure_is_raised():
    def boom():
        raise RuntimeError("worker failed")

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(boom)
        with pytest.raises(RuntimeError, match="worker failed"):
            two_pass_parallel._future_result(future, memory_guard)


def test_a_missing_cathar_future_falls_back_to_the_serial_render():
    assert two_pass_parallel._take_cathar_incumbent({"futures": {}}, lambda: "serial") == "serial"


def test_a_recoverable_cathar_future_is_raised():
    def boom():
        raise RuntimeError("cathar failed")

    with ThreadPoolExecutor(max_workers=1) as pool:
        held = {"futures": {"incumbent": pool.submit(boom)}}
        with pytest.raises(RuntimeError, match="cathar failed"):
            two_pass_parallel._take_cathar_incumbent(held, lambda: "serial")


def test_leftover_cathar_futures_raise_a_recoverable_failure():
    def boom():
        raise RuntimeError("leftover failed")

    with ThreadPoolExecutor(max_workers=1) as pool:
        held = {"futures": {"print": pool.submit(boom)}}
        with pytest.raises(RuntimeError, match="leftover failed"):
            two_pass_parallel._finish_held(held)


def test_overlap_is_refused_when_region_select_is_off(monkeypatch, tmp_path):
    monkeypatch.setattr(two_pass_parallel.cfg, "TWO_PASS_PARALLEL", True)
    monkeypatch.setattr(two_pass_switch, "region_select_on", lambda: False)
    assert two_pass_parallel._overlap_wanted(APL, _wav(tmp_path / "t.wav"), 8.0) is False


def test_overlap_logs_when_the_guards_refuse(monkeypatch, tmp_path):
    lines = []
    monkeypatch.setattr(two_pass_parallel.cfg, "TWO_PASS_PARALLEL", True)
    monkeypatch.setattr(two_pass_switch, "region_select_on", lambda: True)
    monkeypatch.setattr(two_pass_parallel, "beside_ok", lambda *_a: False)
    monkeypatch.setattr(two_pass_parallel.cfg, "TWO_PASS_REGION_CANDIDATES", ["planned_cathar"])
    monkeypatch.setattr(two_pass_parallel, "log_msg", lines.append)
    assert two_pass_parallel._overlap_wanted(APL, _wav(tmp_path / "t.wav"), 8.0) is False
    assert lines == ["    [Two-pass] Whole-tape cathar does not fit beside APL; rendering in series."]
