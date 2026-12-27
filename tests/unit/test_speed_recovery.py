"""Regression cases for interrupted and concurrent two-pass jobs."""

import os
from concurrent.futures import Future
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest

from modules import cathar_job_share, config, memory_guard, processing_job_share, two_pass, two_pass_concurrency
from modules import two_pass_parallel as parallel
from modules import two_pass_stage_share as share
from modules import two_pass_switch as switch


@pytest.mark.parametrize("folder", ["optional", ".temp_work_test"])
def test_worker_wrapped_bytes_filename(tmp_path, monkeypatch, folder):
    log = Mock()
    monkeypatch.setattr(switch, "log_msg", log)
    with pytest.raises(FileNotFoundError) as missing:
        os.stat(os.fsencode(tmp_path / folder / "missing.wav"))
    failure = RuntimeError("worker failed")
    failure.__cause__ = missing.value
    future = Future()
    future.set_exception(failure)
    if folder == "optional":
        assert switch._future_wav("optional", future) is None
        assert log.call_args.kwargs["level"] == "WARNING"
    else:
        with pytest.raises(RuntimeError) as caught:
            switch._future_wav("required", future)
        assert caught.value is failure
        log.assert_not_called()


def _short(source, target):
    Path(target).write_bytes(b"x")
    raise OSError(28, "disk full")


def test_restore_never_exposes_prefix(tmp_path, monkeypatch):
    src, dest = tmp_path / "in", tmp_path / "out"
    src.write_bytes(b"whole")
    dest.write_bytes(b"previous")
    with share.job(tmp_path):
        share.store_file("ffmpeg", "k", src)
        monkeypatch.setattr(share.shutil, "copy2", _short)
        assert not share.restore_file("ffmpeg", "k", dest)
    assert dest.read_bytes() == b"previous"


def test_uncommitted_copy_invisible(tmp_path):
    with share.job(tmp_path) as root:
        entry = root / "ffmpeg" / "k"
        entry.mkdir(parents=True)
        (entry / "result.bin").write_bytes(b"x")
        assert not share.restore_file("ffmpeg", "k", tmp_path / "out")


def test_failed_pair_has_no_manifest(tmp_path, monkeypatch):
    src = tmp_path / "out"
    src.write_bytes(b"whole")
    with share.job(tmp_path):
        monkeypatch.setattr(share.shutil, "copy2", _short)
        processing_job_share._store_neural(share, "k", tmp_path / "in", (src, src))
        assert share.lookup("neural", "k") is None


def test_resume_cannot_replay_model(tmp_path, monkeypatch):
    from modules import processing

    src = tmp_path / "in"
    src.write_bytes(b"audio")
    run = Mock(return_value=(src, src))
    monkeypatch.setattr(processing, "_neural_output_now", run)
    for model in ("", "deepfilternet3"):
        monkeypatch.setattr(config, "NEURAL_MODEL_SWITCH", model)
        with share.job(tmp_path):
            processing_job_share.shared_neural(src, tmp_path, 3, "base", {}, {})
    assert run.call_count == 2


def test_digest_propagates_stat_allocation_failure(monkeypatch):
    error = OSError(12, "Cannot allocate memory")
    path = Mock()
    path.stat.side_effect = error
    monkeypatch.setattr(share, "Path", Mock(return_value=path))
    with pytest.raises(OSError) as caught:
        share.file_digest(__file__)
    assert caught.value is error


def test_missing_hash_bypasses_share(tmp_path, monkeypatch):
    from modules import processing

    dest = tmp_path / "out"
    dest.write_bytes(b"audio")
    run = Mock(return_value=dest)
    monkeypatch.setattr(processing, "_dsp_filter_now", run)
    with share.job(tmp_path):
        for name in ("a", "b"):
            processing_job_share.shared_ffmpeg(tmp_path / name, dest, "f", "desc", 2, 44100, 1)
    assert run.call_count == 2


def test_prep_outside_region(tmp_path, monkeypatch):
    from modules import processing

    prepare = Mock()
    monkeypatch.setattr(processing, "_resolve_preconditioned_audio", prepare)
    monkeypatch.setattr(two_pass, "_memo_scan", Mock(return_value={}))
    monkeypatch.setattr(switch.two_pass_maps, "with_tape_maps", Mock(return_value={}))
    switch._prep_apl(dict(original="in", folder=tmp_path, duration=3), parallel.APL, {})
    assert tmp_path / "region_auto_pure_linear" not in prepare.call_args.args[0].parents


def test_failed_tape_joins_early(monkeypatch):
    pool, future = Mock(), Future()
    future.set_exception(ValueError("failed group"))
    monkeypatch.setattr(parallel, "enabled", lambda: True)
    monkeypatch.setattr(two_pass_concurrency, "enabled", lambda: False)
    monkeypatch.setattr(two_pass.mains_vote.filters, "SCANNER_MAINS_VOTE", "confirmed")
    monkeypatch.setattr(two_pass, "ThreadPoolExecutor", Mock(return_value=nullcontext(pool)))
    monkeypatch.setattr(two_pass, "submit_in_context", Mock(return_value=future))
    monkeypatch.setattr(parallel, "tape_renders", Mock(side_effect=MemoryError))
    with pytest.raises(MemoryError) as failure:
        two_pass._tape_and_groups("auto", "in", "dir", None, ("cathar", {}, 3))
    pool.shutdown.assert_called_once_with(wait=True, cancel_futures=True)
    assert "failed group" in failure.value.__notes__[0]


def test_failed_tape_before_family_vote_has_no_worker_to_join(monkeypatch):
    monkeypatch.setattr(parallel, "enabled", lambda: True)
    monkeypatch.setattr(two_pass_concurrency, "enabled", lambda: False)
    monkeypatch.setattr(two_pass.mains_vote.filters, "SCANNER_MAINS_VOTE", "family")
    monkeypatch.setattr(parallel, "tape_renders", Mock(side_effect=MemoryError("tape")))
    submit = Mock()
    monkeypatch.setattr(two_pass, "submit_in_context", submit)
    with pytest.raises(MemoryError, match="tape"):
        two_pass._tape_and_groups("auto", "in", "dir", None, ("cathar", {}, 3))
    submit.assert_not_called()


def test_combined_budget(monkeypatch):
    monkeypatch.setattr(parallel, "enabled", lambda: True)
    monkeypatch.setattr(parallel, "need_gb", lambda seconds, engine: 8)
    monkeypatch.setattr(parallel, "_vram_fits", lambda jobs: True)
    monkeypatch.setattr(two_pass_concurrency, "ram_fits", lambda need: need <= 12)
    monkeypatch.setattr(two_pass_concurrency, "runs_beside", lambda *args: False)
    assert not parallel.beside_ok(300, parallel.APL)


def test_retry_reclaims(monkeypatch):
    claim = Mock(side_effect=[None, Mock()])
    monkeypatch.setattr(share, "_claim", claim)
    assert share.coalesce("neural", "k", lambda: None, lambda: claim.call_count) == 2


@pytest.mark.parametrize(
    "inner", [FileNotFoundError(2, "gone", ".temp_work_test/a.wav"), RuntimeError("Error opening '.temp_work_test/a.wav': System error.")]
)
def test_deep_work_failure(inner):
    for _ in range(6):
        outer = RuntimeError("worker")
        outer.__context__ = inner
        inner = outer
    with pytest.raises(RuntimeError):
        memory_guard.reraise_unrecoverable(inner)


def test_neural_bytes_and_corrupt_member(tmp_path):
    original, clean = tmp_path / "original", tmp_path / "clean"
    clean.write_bytes(b"clean audio")
    with share.job(tmp_path) as root:
        assert processing_job_share._store_neural(share, "k", original, (original, clean))
        src, result = processing_job_share._restore_neural(share, "k", original, tmp_path)
        assert (src, result.read_bytes()) == (original, clean.read_bytes())
        generation = share.lookup("neural", "k")["generation"]
        (root / "neural" / "k" / f"{generation}_denoised.wav").write_bytes(b"x")
        assert processing_job_share._restore_neural(share, "k", original, tmp_path) is None
        assert result.read_bytes() == clean.read_bytes()


def test_fatal_failure_wakes_waiter(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    waiting = Event()
    with share.job(tmp_path), ThreadPoolExecutor(max_workers=1) as pool:
        owner = share._claim("scan", "k")
        wait = owner.wait

        def park():
            waiting.set()
            return wait(5)

        monkeypatch.setattr(owner, "wait", park)
        future = pool.submit(share._claim, "scan", "k")
        assert waiting.wait(5)
        with pytest.raises(MemoryError):
            share._owned("scan", "k", owner, lambda: None, Mock(side_effect=MemoryError))
        with pytest.raises(MemoryError):
            future.result(timeout=5)


def test_tape_reservation_released(monkeypatch):
    from modules import ram_reservations as ram

    monkeypatch.setattr(ram, "headroom_gb", lambda: (20, 12))
    monkeypatch.setattr(ram, "budget_gb", lambda: 18)
    with ram.tape_pair(13) as admitted:
        assert not admitted

    def fail():
        with ram.tape_pair(11) as admitted, ram.reserved("neural", 5):
            assert admitted
            assert sum(ram.held_gb().values()) == 11
            raise MemoryError

    with pytest.raises(MemoryError):
        fail()
    assert not ram.held_gb()


def test_failed_refresh_preserves_committed_pair(tmp_path):
    source = tmp_path / "input"
    first, second = tmp_path / "first", tmp_path / "second"
    first.write_bytes(b"old1")
    second.write_bytes(b"old2")
    with share.job(tmp_path):
        assert processing_job_share._store_neural(share, "k", source, (first, second))
        first.write_bytes(b"new1")
        assert not processing_job_share._store_neural(share, "k", source, (first, tmp_path / "absent"))
        restored = processing_job_share._restore_neural(share, "k", source, tmp_path)
        assert tuple(map(Path.read_bytes, restored)) == (b"old1", b"old2")


def test_missing_noiseprint_bypasses_cache(tmp_path):
    assert cathar_job_share._share_args(share, ["denoise", "--noiseprint", str(tmp_path / "gone.json")]) is None


def test_vanished_work_noiseprint_is_fatal(tmp_path):
    folder = tmp_path / ".temp_work_test"
    folder.mkdir()
    with pytest.raises(FileNotFoundError):
        cathar_job_share._share_args(share, ["denoise", "--noiseprint", str(folder / "gone.json")])


def test_reader_keeps_one_manifest_across_refresh(tmp_path, monkeypatch):
    source, member = tmp_path / "input", tmp_path / "member"
    with share.job(tmp_path):
        member.write_bytes(b"old")
        processing_job_share._store_neural(share, "k", source, (member, member))
        snapshot = share.lookup("neural", "k")
        member.write_bytes(b"new")
        processing_job_share._store_neural(share, "k", source, (member, member))
        latest = share.lookup("neural", "k")
        lookup = Mock(side_effect=[snapshot, latest, latest])
        monkeypatch.setattr(share, "lookup", lookup)
        restored = processing_job_share._restore_neural(share, "k", source, tmp_path)
        assert tuple(map(Path.read_bytes, restored)) == (b"old", b"old")
        lookup.assert_called_once_with("neural", "k")


def test_resumed_prep_publishes_current_notch(tmp_path, monkeypatch):
    from modules import filters, processing

    def record_graph(output_wav, filter_str, **_kwargs):
        output_wav.write_bytes(filter_str.encode())
        return output_wav

    src = tmp_path / "source.wav"
    src.write_bytes(b"source")
    strategy = {"precondition_filters": {"crt_notch_hz": 15625}}
    held = dict(original=src, folder=tmp_path, duration=3)
    monkeypatch.setattr(two_pass, "_memo_scan", Mock(return_value=strategy))
    monkeypatch.setattr(switch.two_pass_maps, "with_tape_maps", Mock(return_value=strategy))
    monkeypatch.setattr(filters, "is_valid_audio", Path.is_file)
    run = Mock(side_effect=record_graph)
    monkeypatch.setattr(filters, "_run_ffmpeg_filter_step", run)
    monkeypatch.setattr(filters, "CRT_NOTCH_Q", 30)
    with share.job(tmp_path):
        switch._prep_apl(held, parallel.APL, {})
    monkeypatch.setattr(filters, "CRT_NOTCH_Q", 60)
    with share.job(tmp_path):
        switch._prep_apl(held, parallel.APL, {})
        region = tmp_path / "region_auto_pure_linear"
        region.mkdir()
        result, _ = processing._resolve_preconditioned_audio(region, src, 3, parallel.APL, strategy)
    assert b"bandreject=f=15625.0:width_type=q:w=60" in result.read_bytes()
    assert run.call_count == 2
