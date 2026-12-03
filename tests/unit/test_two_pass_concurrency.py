"""Two-pass's cathar renders on a worker (`modules/two_pass_concurrency.py`): the same renders, gate and stitch."""

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from modules import (
    batch_jobs,
    cathar_declip_split,
    denoise_chunking,
    log_context,
    memory_guard,
    process_owner,
    processing,
    ram_reservations,
    two_pass,
    two_pass_concurrency,
    utils,
)
from modules.vhs_segments import Segmentation
from tests.unit.test_two_pass import RATE, _scene, _wav
from tests.unit.test_two_pass_incumbent import _judge_by_name


def _two_pass_run(tmp_path, monkeypatch, concurrent):
    """A mocked auto two-pass on three groups (both engines rendered, the ear pick on); returns what it produced."""
    tmp_path.mkdir()
    original = _wav(tmp_path / "o.wav", np.sin(np.arange(6 * RATE) / 5.0))
    scenes = [_scene(0, RATE * 2, 0), _scene(RATE * 2, RATE * 4, 1, "music"), _scene(RATE * 4, RATE * 6, 2, crackle=True)]
    monkeypatch.setattr(two_pass, "_segmentation", lambda *_a: Segmentation(RATE, scenes, []))
    monkeypatch.setattr(two_pass, "_scan", lambda _source, engine: {"mode": "auto_pure_linear" if engine == "auto" else engine})
    threads = []

    def fake_render(source, folder, engine, strategy, duration=None):
        del duration
        threads.append((engine, threading.current_thread().name))
        if engine == "cathar":
            time.sleep(0.05)
        Path(folder).mkdir(parents=True, exist_ok=True)
        out = Path(folder) / f"{engine}.wav"
        data, rate = sf.read(str(source))
        sf.write(str(out), data * (0.5 if engine == "cathar" else 0.8) + len(strategy) * 1e-3, rate, subtype="FLOAT")
        return out

    monkeypatch.setattr(two_pass, "_render_now", fake_render)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_ENGINE_EAR_PICK", True)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_EAR_PICK_MIN_S", 0.0)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_ENGINE_PER_SCENE", True)
    monkeypatch.setattr(two_pass.cfg, "TWO_PASS_CONCURRENT_CATHAR", concurrent)
    _judge_by_name(monkeypatch, {"incumbent": 2.0, "cathar": 0.2, "auto_pure_linear": 1.0})
    calls = {}
    monkeypatch.setattr(processing, "_align_stems", lambda ref, src, dst, **kw: calls.update(align=src) or Path(dst).write_bytes(b"x"))
    monkeypatch.setattr(processing, "_final_mux_single_audio_step", lambda *a, **kw: None)
    assert two_pass.run("auto", tmp_path, original, tmp_path / "v.mkv", tmp_path / "out.mkv", 6.0) is True
    renders = {path.relative_to(tmp_path).as_posix(): sf.read(str(path))[0] for path in sorted(tmp_path.glob("two_pass/group_*/*.wav"))}
    groups = json.loads((tmp_path / "two_pass" / "groups.json").read_text(encoding="utf-8"))
    return sf.read(str(calls["align"]))[0], renders, groups, threads


def test_concurrent_cathar_renders_give_the_serial_renders_gate_and_stitch(tmp_path, monkeypatch):
    serial = _two_pass_run(tmp_path / "serial", monkeypatch, False)
    concurrent = _two_pass_run(tmp_path / "concurrent", monkeypatch, True)
    assert np.array_equal(serial[0], concurrent[0])
    _assert_same_renders(serial[1], concurrent[1])
    assert serial[2] == concurrent[2]
    assert _render_threads(serial[3]) == {"MainThread"}
    assert {name.split("_")[0] for name in _render_threads(concurrent[3], "cathar")} == {"two-pass-cathar"}


def _assert_same_renders(serial, concurrent):
    """The same group files, three cathar renders among them, sample for sample."""
    assert serial.keys() == concurrent.keys()
    assert sum(name.endswith("/cathar.wav") for name in serial) == 3
    assert all(np.array_equal(serial[name], concurrent[name]) for name in serial)


def _render_threads(threads, engine=None):
    """The threads the renders (of `engine`, or all) ran on."""
    return {name for rendered, name in threads if engine in (None, rendered)}


@pytest.mark.parametrize(
    ("engine", "skip_case", "ear_pick", "wanted"),
    [
        (None, False, True, False),
        ("cathar", False, False, True),
        ("auto_pure_linear", False, False, False),
        ("auto_pure_linear", False, True, True),
        ("auto_pure_linear", True, True, True),
        ("cathar", True, True, False),
        ("auto_pure_linear", True, False, False),
    ],
)
def test_wants_cathar_follows_the_serial_flow(engine, skip_case, ear_pick, wanted):
    assert two_pass_concurrency.wants_cathar(engine, skip_case, ear_pick, "cathar") is wanted


def test_the_worker_hands_each_queued_render_over_once_and_reraises_its_failure(monkeypatch):
    monkeypatch.setattr(two_pass_concurrency.cfg, "TWO_PASS_CONCURRENT_CATHAR", True)
    assert two_pass_concurrency.take("f", "cathar") is None

    def fail():
        raise RuntimeError("cathar failed")

    with two_pass_concurrency.worker() as worker:
        worker.submit(two_pass_concurrency.render_key("f", "cathar"), "[G1 cathar] ", lambda: Path("f/cathar.wav"))
        worker.submit(two_pass_concurrency.render_key("g", "cathar"), "[G2 cathar] ", fail)
        assert two_pass_concurrency.take("f", "cathar").result() == Path("f/cathar.wav")
        assert two_pass_concurrency.take("f", "cathar") is None
        with pytest.raises(RuntimeError, match="cathar failed"):
            two_pass_concurrency.take("g", "cathar").result()
    assert two_pass_concurrency.take("g", "cathar") is None


def test_the_worker_is_off_with_the_switch(monkeypatch):
    monkeypatch.setattr(two_pass_concurrency.cfg, "TWO_PASS_CONCURRENT_CATHAR", False)
    with two_pass_concurrency.worker() as worker:
        assert worker is None


def test_group_labels():
    assert two_pass_concurrency.group_label(0) == "[G1] "
    assert two_pass_concurrency.group_label(2, "cathar") == "[G3 cathar] "


def test_log_prefix_goes_after_the_leading_whitespace_and_only_in_its_thread(monkeypatch):
    printed = []
    monkeypatch.setattr(utils, "_print_log_message", printed.append)
    monkeypatch.setattr(utils, "_append_log_file", lambda *_a: None)
    with log_context.log_prefix("[G1] "):
        utils.log_msg("    [Two-pass] hello")
        other = threading.Thread(target=lambda: utils.log_msg("  plain"))
        other.start()
        other.join()
    utils.log_msg("after")
    assert printed == ["    [G1] [Two-pass] hello", "  plain", "after"]


def test_an_error_while_unwinding_cancels_the_queue_and_kills_the_running_render(monkeypatch):
    monkeypatch.setattr(two_pass_concurrency.cfg, "TWO_PASS_CONCURRENT_CATHAR", True)
    started, release, ran, killed = threading.Event(), threading.Event(), [], []
    monkeypatch.setattr(two_pass_concurrency, "kill_thread_processes", lambda ident: killed.append(ident) or release.set())

    def running():
        started.set()
        release.wait(5)

    with pytest.raises(ValueError, match="main thread"):
        with two_pass_concurrency.worker() as worker:
            worker.submit(("a", "cathar"), "", running)
            worker.submit(("b", "cathar"), "", lambda: ran.append("b"))
            started.wait(5)
            raise ValueError("main thread")
    assert killed and not ran


def test_an_early_end_aborts_the_active_worker(monkeypatch):
    monkeypatch.setattr(two_pass_concurrency.cfg, "TWO_PASS_CONCURRENT_CATHAR", True)
    aborted = []
    with two_pass_concurrency.worker() as worker:
        monkeypatch.setattr(worker, "abort", lambda: aborted.append(1))
        two_pass_concurrency.abort_active()
    two_pass_concurrency.abort_active()
    assert aborted == [1]


def test_kill_thread_processes_kills_only_that_threads_commands(monkeypatch):
    mine, other = mock_process(1, 7), mock_process(2, 8)
    monkeypatch.setattr(two_pass_concurrency, "running_processes", lambda: [mine, other])
    killed = []
    monkeypatch.setattr(two_pass_concurrency.process_watchdog, "kill_process_tree", killed.append)
    two_pass_concurrency.kill_thread_processes(7)
    assert killed == [1]


def mock_process(pid, ident):
    """A stand-in for a running command started by thread `ident`."""
    return type("P", (), {"pid": pid, "started_by": ident})()


def test_an_unused_failed_render_is_logged_or_reraised_when_unrecoverable(monkeypatch):
    monkeypatch.setattr(two_pass_concurrency.cfg, "TWO_PASS_CONCURRENT_CATHAR", True)
    logged = []
    monkeypatch.setattr(two_pass_concurrency, "log_msg", lambda message, **_kw: logged.append(message))

    def fail():
        raise RuntimeError("cathar failed")

    with two_pass_concurrency.worker() as worker:
        worker.submit(("a", "cathar"), "", fail)
    assert "unused cathar render failed" in logged[-1]
    monkeypatch.setattr(memory_guard, "reraise_unrecoverable", lambda exc, inputs=(): (_ for _ in ()).throw(exc))
    with pytest.raises(RuntimeError, match="cathar failed"):
        with two_pass_concurrency.worker() as worker:
            worker.submit(("a", "cathar"), "", fail)


def test_a_render_whose_ram_is_not_free_is_left_to_the_main_thread(monkeypatch, tmp_path):
    monkeypatch.setattr(two_pass_concurrency.cfg, "TWO_PASS_CONCURRENT_CATHAR", True)
    monkeypatch.setattr(two_pass_concurrency, "ram_fits", lambda need: need < 10)
    calls = []
    monkeypatch.setattr(two_pass, "_render_now", lambda *a, **_kw: calls.append(threading.current_thread().name) or Path("main.wav"))
    with two_pass_concurrency.worker() as worker:
        worker.submit(two_pass_concurrency.render_key(tmp_path, "cathar"), "", lambda: Path("worker.wav"), 50.0)
        assert two_pass.render(tmp_path / "s.wav", tmp_path, "cathar", {}) == Path("main.wav")
    assert calls == ["MainThread"]


def test_ram_fits_reads_the_available_memory(monkeypatch):
    import psutil

    monkeypatch.setattr(psutil, "virtual_memory", lambda: type("V", (), {"available": 8 * 2**30})())
    assert two_pass_concurrency.ram_fits(0) and two_pass_concurrency.ram_fits(7.9)
    assert not two_pass_concurrency.ram_fits(8.1)


def test_concurrent_log_lines_are_all_counted(monkeypatch):
    monkeypatch.setattr(utils, "_print_log_message", lambda _m: None)
    monkeypatch.setattr(utils, "_append_log_file", lambda *_a: None)
    before = utils._LEVEL_COUNTS["INFO"]
    _run_threads([threading.Thread(target=_log_many) for _ in range(4)])
    assert utils._LEVEL_COUNTS["INFO"] - before == 800


def _log_many():
    for _ in range(200):
        utils.log_msg("x")


def _run_threads(threads):
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def test_an_abort_stops_the_workers_next_command_and_waits_for_the_worker(monkeypatch):
    monkeypatch.setattr(two_pass_concurrency.cfg, "TWO_PASS_CONCURRENT_CATHAR", True)
    monkeypatch.setattr(process_owner, "STOPPED", set())
    started, release, outcome = threading.Event(), threading.Event(), []
    monkeypatch.setattr(two_pass_concurrency, "kill_thread_processes", lambda owner: release.set())
    monkeypatch.setattr(utils.subprocess, "Popen", lambda *_a, **_kw: outcome.append("started"))

    def render():
        started.set()
        release.wait(5)
        time.sleep(0.05)
        try:
            utils._start_process(["cathar", "next-step"])
        except utils.RunStoppingError:
            outcome.append("refused")

    with pytest.raises(ValueError):
        with two_pass_concurrency.worker() as worker:
            worker.submit(("a", "cathar"), "", render)
            started.wait(5)
            raise ValueError("main thread")
    assert outcome == ["refused"]
    assert worker.owner not in process_owner.STOPPED


def test_a_render_that_does_not_fit_beside_apl_runs_serially_with_the_same_output(tmp_path, monkeypatch):
    serial = _two_pass_run(tmp_path / "serial", monkeypatch, False)
    asked = []
    monkeypatch.setattr(two_pass_concurrency, "runs_beside", _never_beside(asked))
    held = _two_pass_run(tmp_path / "held", monkeypatch, True)
    assert np.array_equal(serial[0], held[0])
    _assert_same_renders(serial[1], held[1])
    assert serial[2] == held[2]
    assert _render_threads(held[3]) == {"MainThread"}
    assert _asked_against_the_longest(asked) == 3


def _asked_against_the_longest(asked):
    """How many renders were asked about, each against a group at least its own length."""
    assert all(longest >= seconds for seconds, longest in asked)
    return len(asked)


def _never_beside(asked):
    """A `runs_beside` that records its question and never lets the render run beside APL."""

    def answer(seconds, longest):
        asked.append((seconds, longest))
        return False

    return answer


def _declip(monkeypatch, chunked):
    """cathar's declip settings and an 8-core machine."""
    monkeypatch.setattr(two_pass_concurrency.cfg, "CATHAR_DECLIP_CHUNKED", chunked, raising=False)
    monkeypatch.setattr(two_pass_concurrency.cfg, "CATHAR_DECLIP_CHUNK_MINUTES", 5.0, raising=False)
    monkeypatch.setattr(batch_jobs, "physical_cores", lambda: 8)


def test_the_cathar_need_is_the_whole_file_declips(monkeypatch):
    _declip(monkeypatch, False)
    hour = two_pass_concurrency.cathar_render_need_gb(3600, 64.0)
    assert hour == pytest.approx(batch_jobs.CATHAR_RENDER_BASE_GB + 0.3 + batch_jobs.CATHAR_RAM_GB_PER_HOUR)
    assert two_pass_concurrency.cathar_render_need_gb(0, None) == pytest.approx(batch_jobs.CATHAR_RENDER_BASE_GB + 0.3)


def test_a_declip_past_the_machine_takes_the_chunk_bounded_need(monkeypatch):
    _declip(monkeypatch, False)
    # 4 h would need 112 GB whole: the declip chunks itself, 8 five-minute parts at once.
    four = two_pass_concurrency.cathar_render_need_gb(4 * 3600, 64.0)
    assert four == pytest.approx(batch_jobs.CATHAR_RENDER_BASE_GB + 8 * (0.3 + batch_jobs.CATHAR_RAM_GB_PER_HOUR / 2 / 12))


def test_chunked_declip_takes_the_chunk_bounded_need(monkeypatch):
    _declip(monkeypatch, True)
    whole = batch_jobs.CATHAR_RENDER_BASE_GB + 0.3 + batch_jobs.CATHAR_RAM_GB_PER_HOUR
    assert two_pass_concurrency.cathar_render_need_gb(3600, 64.0) < whole
    assert two_pass_concurrency.chunked_declip_need_gb(0.0) == 0.0


def test_the_apl_peak_counts_its_neural_chunk(monkeypatch):
    monkeypatch.setattr(denoise_chunking, "NEURAL_CHUNK_SECONDS", 0.0)
    # 64 GB: one-hour neural chunks; a 20 min group's APL peak is 7 + 2.4 + 10.7 GB.
    assert batch_jobs.apl_render_peak_gb(1200, 64.0) == pytest.approx(7.0 + 7.2 / 3 + 32.0 / 3)
    assert batch_jobs.apl_render_peak_gb(4 * 3600, 64.0) == pytest.approx(7.0 + 7.2 * 4 + 32.0)


def test_the_fit_counts_both_peaks(monkeypatch):
    monkeypatch.setattr(denoise_chunking, "NEURAL_CHUNK_SECONDS", 0.0)
    assert batch_jobs.concurrent_render_fits(10.0, 1200, 64.0)
    assert not batch_jobs.concurrent_render_fits(30.0, 3600, 64.0)
    assert not batch_jobs.concurrent_render_fits(1.0, 60, None)


def test_runs_beside_reads_the_machine(monkeypatch):
    monkeypatch.setattr(batch_jobs, "total_ram_gb", lambda: 64.0)
    assert two_pass_concurrency.runs_beside(600, 1200)
    assert not two_pass_concurrency.runs_beside(4 * 3600, 4 * 3600)


@pytest.mark.parametrize("hours", [0.0, 0.5, 1.0, 1.2, 1.3, 2.0, 4.0])
@pytest.mark.parametrize("total", [None, 16.0, 64.0, 128.0])
def test_the_scheduler_and_the_render_take_one_declip_decision(monkeypatch, tmp_path, hours, total):
    """`cathar_render_need_gb` charges the path `needs_chunks` makes the render take, on every length and machine."""
    _declip(monkeypatch, False)
    tape = SimpleNamespace(frames=int(hours * 3600 * 1000), samplerate=1000, channels=2)
    monkeypatch.setattr(cathar_declip_split.sf, "info", lambda _path: tape)
    monkeypatch.setattr(cathar_declip_split, "total_ram_gb", lambda: total)
    monkeypatch.setattr(cathar_declip_split, "log_msg", lambda *_a, **_kw: None)
    chunks = cathar_declip_split.needs_chunks(tmp_path / "tape.wav")
    need = two_pass_concurrency.cathar_render_need_gb(hours * 3600, total) - batch_jobs.CATHAR_RENDER_BASE_GB
    expected = cathar_declip_split.chunked_need_gb(hours * 3600, 2) if chunks else cathar_declip_split.whole_need_gb(hours * 3600, 1.0, 2)
    assert need == pytest.approx(expected)
    assert chunks == cathar_declip_split.declips_in_chunks(hours * 3600, 2, total)


def test_a_render_whose_ram_is_not_free_never_waits_for_the_reservation(monkeypatch):
    """`ram_fits` is read before the reservation: a deferred render returns at once, holding nothing."""
    monkeypatch.setattr(two_pass_concurrency, "ram_fits", lambda need: False)
    monkeypatch.setattr(ram_reservations, "reserved", lambda *_a: pytest.fail("reserved before the fit check"))
    worker = two_pass_concurrency.Worker()
    worker.submit("k", "", lambda: "ran", 50.0)
    assert worker.take("k").result() is two_pass_concurrency.DEFERRED
    worker.close()
