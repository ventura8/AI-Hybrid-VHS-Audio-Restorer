"""A two-pass render's WARNING and ERROR count follows it into its helper threads and stays out of other renders."""

import json
import logging
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf

from modules import cathar_declip_split, clip_native, separator_log, two_pass_reuse, utils


def _stereo(tmp_path):
    audio = np.random.default_rng(1).uniform(-1, 1, (4410, 2)).astype(np.float32)
    path = tmp_path / "in.wav"
    sf.write(str(path), audio, 44100, subtype="FLOAT")
    return path


def _declip_warning(tmp_path, monkeypatch):
    """A producer that declips through the real part pool, whose mocked command logs an ERROR on a worker thread."""
    threads = []
    monkeypatch.setattr(cathar_declip_split, "running_processes", lambda: [])

    def run(cmd, **_kwargs):
        threads.append(threading.get_ident())
        utils.log_msg("cathar failed, retrying", is_error=True)
        sf.write(cmd[-2], sf.read(cmd[-4], dtype="float32")[0], 44100, subtype="FLOAT")

    monkeypatch.setattr(cathar_declip_split, "run_command_with_progress", run)
    source = _stereo(tmp_path)

    def produce():
        cathar_declip_split.declip_channels(["declip"], source, tmp_path / "out.tmp.wav")

    return produce, threads


def test_an_error_on_a_declip_worker_marks_the_render_degraded(tmp_path, monkeypatch):
    produce, threads = _declip_warning(tmp_path, monkeypatch)
    engine_dir = tmp_path / "cathar"
    two_pass_reuse.guarded(engine_dir, "d", produce)
    assert threads
    assert threading.get_ident() not in threads
    assert not two_pass_reuse.reusable(engine_dir, "d")


def test_a_concurrent_renders_warning_leaves_this_render_clean(tmp_path):
    started, logged = threading.Event(), threading.Event()

    def noisy():
        started.wait(5)
        utils.log_msg("other render", level="WARNING")
        logged.set()

    def quiet():
        started.set()
        logged.wait(5)

    other = threading.Thread(target=lambda: two_pass_reuse.guarded(tmp_path / "apl", "d", noisy))
    other.start()
    two_pass_reuse.guarded(tmp_path / "cathar", "d", quiet)
    other.join()
    assert two_pass_reuse.reusable(tmp_path / "cathar", "d")
    assert not two_pass_reuse.reusable(tmp_path / "apl", "d")


def test_nested_scopes_count_into_the_enclosing_one_and_none_outside():
    with utils.render_problem_scope() as outer:
        with utils.render_problem_scope() as inner:
            utils.log_msg("inner", level="WARNING")
        with ThreadPoolExecutor(max_workers=1) as pool:
            utils.submit_in_context(pool, utils.log_msg, "worker", False, True, "WARNING").result()
    assert (inner.count, outer.count) == (1, 2)
    before = utils.thread_problem_count()
    utils.log_msg("no scope", level="WARNING")
    assert utils.thread_problem_count() == before + 1
    assert outer.count == 2


def test_a_separator_record_counts_into_the_scope():
    separator_log.watch_separator_log()
    with utils.render_problem_scope() as scope:
        logging.getLogger("audio_separator.test").warning("model fell back")
    assert scope.count == 1


def _probe_entry(monkeypatch, entry):
    out = json.dumps({"streams": [entry]}).encode()
    monkeypatch.setattr(clip_native.subprocess, "run", lambda *_a, **_k: subprocess.CompletedProcess([], 0, out, b""))


def test_a_lossless_source_with_no_rate_is_read_at_the_wavs(monkeypatch):
    seen = []
    _probe_entry(monkeypatch, {"codec_name": "pcm_s16le", "channels": 2, "sample_rate": "N/A"})
    monkeypatch.setattr(clip_native, "_summaries", lambda *args: seen.append(args[4]) or [[]])
    monkeypatch.setattr(clip_native.declip_threshold, "summaries_clipped", lambda _polarity: True)
    assert clip_native._native_verdict("s.wav", None, 44100 * 4, 44100) is True
    assert seen == [44100]


def test_a_coded_source_with_no_rate_still_reads_as_coded(monkeypatch):
    messages = []
    _probe_entry(monkeypatch, {"codec_name": "aac", "channels": 2})
    monkeypatch.setattr(clip_native, "log_msg", lambda message, **_k: messages.append(message))
    assert clip_native._native_verdict("s.m4a", None, 44100, 44100) is None
    assert "aac source" in messages[0]


def test_the_reported_rate():
    assert [clip_native._reported_rate(v) for v in ("48000", 32000, None, "N/A", "0", "")] == [48000, 32000, None, None, None, None]
