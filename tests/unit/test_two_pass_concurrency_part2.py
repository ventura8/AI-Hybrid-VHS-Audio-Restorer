"""Second half of the tests of ``test_two_pass_concurrency`` (split to keep each file's maintainability index at or above 20)."""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from modules import (
    batch_jobs,
    cathar_declip_split,
    config,
    denoise_chunking,
    process_owner,
    ram_reservations,
    two_pass_concurrency,
    utils,
)
from tests.unit.test_two_pass_concurrency import (
    _asked_against_the_longest,
    _assert_same_renders,
    _declip,
    _log_many,
    _never_beside,
    _render_threads,
    _run_threads,
    _two_pass_run,
)

pytestmark = pytest.mark.usefixtures("group_engines")


def test_concurrent_log_lines_are_all_counted(monkeypatch):
    monkeypatch.setattr(utils, "_print_log_message", lambda _m: None)
    monkeypatch.setattr(utils, "_append_log_file", lambda *_a: None)
    before = utils._LEVEL_COUNTS["INFO"]
    _run_threads([threading.Thread(target=_log_many) for _ in range(4)])
    assert utils._LEVEL_COUNTS["INFO"] - before == 800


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

    owners = []

    def unwind():
        with two_pass_concurrency.worker() as worker:
            owners.append(worker)
            worker.submit(("a", "cathar"), "", render)
            started.wait(5)
            raise ValueError("main thread")

    with pytest.raises(ValueError):
        unwind()
    assert outcome == ["refused"]
    assert owners[0].owner not in process_owner.STOPPED


def test_a_render_that_does_not_fit_beside_apl_runs_serially_with_the_same_output(tmp_path, monkeypatch):
    serial = _two_pass_run(tmp_path / "serial", monkeypatch, False)
    asked = []
    monkeypatch.setattr(two_pass_concurrency, "runs_beside", _never_beside(asked))
    held = _two_pass_run(tmp_path / "held", monkeypatch, True)
    assert np.array_equal(serial[0], held[0])
    _assert_same_renders(serial[1], held[1])
    assert serial[2] == held[2]
    assert _render_threads(held[3]) == {"MainThread"}
    # One early whole-tape fit check, then one ask per group against the longest.
    assert _asked_against_the_longest(asked) == 4


def test_the_cathar_need_is_the_whole_file_declips(monkeypatch):
    _declip(monkeypatch, False)
    hour = two_pass_concurrency.cathar_render_need_gb(3600, 64.0)
    assert hour == pytest.approx(batch_jobs.CATHAR_RENDER_BASE_GB + 0.6 + batch_jobs.CATHAR_RAM_GB_PER_HOUR)
    assert two_pass_concurrency.cathar_render_need_gb(0, None) == pytest.approx(batch_jobs.CATHAR_RENDER_BASE_GB + 0.6)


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


def _vr(monkeypatch):
    monkeypatch.setattr(batch_jobs, "separator_gb_per_hour", lambda: denoise_chunking.HOST_GB_PER_HOUR)


def test_the_apl_peak_counts_its_neural_chunk(monkeypatch):
    monkeypatch.setattr(denoise_chunking, "NEURAL_CHUNK_SECONDS", 0.0)
    _vr(monkeypatch)
    # 64 GB: one-hour neural chunks; a 20 min group's APL peak with a VR model is 7 + 2.4 + 10.7 GB.
    assert batch_jobs.apl_render_peak_gb(1200, 64.0) == pytest.approx(7.0 + 7.2 / 3 + 32.0 / 3)
    assert batch_jobs.apl_render_peak_gb(4 * 3600, 64.0) == pytest.approx(7.0 + 7.2 * 4 + 32.0)


def test_the_mdxc_peak_takes_its_measured_rate(monkeypatch):
    monkeypatch.setattr(denoise_chunking, "NEURAL_CHUNK_SECONDS", 0.0)
    monkeypatch.setattr(config, "APL_NEURAL_MODEL", "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt")
    monkeypatch.setattr(config, "APL_MUSIC_NEURAL_MODEL", "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt")
    monkeypatch.setattr(config, "TWO_PASS_MODEL_SWITCH", False)
    assert batch_jobs.separator_gb_per_hour() == batch_jobs.MDXC_HOST_GB_PER_HOUR == 24.0
    assert batch_jobs.apl_render_peak_gb(1200, 64.0) == pytest.approx(7.0 + 7.2 / 3 + 24.0 / 3)
    # The chunk length stays the VR rate's: one hour on 64 GB.
    assert batch_jobs.apl_render_peak_gb(4 * 3600, 64.0) == pytest.approx(7.0 + 7.2 * 4 + 24.0)


def test_a_vr_model_anywhere_keeps_the_vr_rate(monkeypatch):
    monkeypatch.setattr(config, "APL_NEURAL_MODEL", "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt")
    monkeypatch.setattr(config, "APL_MUSIC_NEURAL_MODEL", "UVR-DeNoise.pth")
    monkeypatch.setattr(config, "TWO_PASS_MODEL_SWITCH", False)
    assert batch_jobs.separator_gb_per_hour() == denoise_chunking.HOST_GB_PER_HOUR
    monkeypatch.setattr(config, "APL_MUSIC_NEURAL_MODEL", "")
    # An empty music model follows the chain's VR choice.
    assert batch_jobs.separator_gb_per_hour() == denoise_chunking.HOST_GB_PER_HOUR
    monkeypatch.setattr(config, "APL_MUSIC_NEURAL_MODEL", "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt")
    monkeypatch.setattr(config, "TWO_PASS_MODEL_SWITCH", True)
    assert batch_jobs.separator_gb_per_hour() == denoise_chunking.HOST_GB_PER_HOUR


def test_the_fit_counts_both_peaks(monkeypatch):
    monkeypatch.setattr(denoise_chunking, "NEURAL_CHUNK_SECONDS", 0.0)
    _vr(monkeypatch)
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
    expected = cathar_declip_split.chunked_need_gb(hours * 3600, 2) if chunks else cathar_declip_split.split_need_gb(hours * 3600, 1.0, 2)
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
