"""Review gaps: the whole-file declip's commit-limit refusal, and a gap probe that cannot start fails the file."""

import subprocess
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from modules import audio_gaps, batch_free_memory, cathar, cathar_declip_split, memory_guard, process_start


def _mono(tmp_path, seconds=2):
    wav = tmp_path / "m.wav"
    sf.write(str(wav), np.zeros((8000 * seconds, 1), dtype=np.float32), 8000, subtype="FLOAT")
    return wav


def test_the_whole_file_declip_past_the_commit_limit_fails_the_file(monkeypatch, tmp_path):
    """A mono whole-file declip whose need passes RAM plus the page file is refused before cathar starts, naming
    its need and the limit; within the limit, or with it unknown, the runner runs unchanged."""
    wav = _mono(tmp_path)
    monkeypatch.setattr(cathar, "CATHAR_DECLIP_CHUNKED", False)
    monkeypatch.setattr(cathar_declip_split, "needs_chunks", lambda _w: False)
    calls = []
    monkeypatch.setattr(cathar, "_run_whole_file", lambda *a: calls.append(a))
    need = cathar_declip_split.whole_need_gb(16000, 8000, 1)
    monkeypatch.setattr(batch_free_memory, "commit_limit_gb", lambda: need / 2)
    runner = cathar._declip_runner(wav, 1.0)
    with pytest.raises(memory_guard.UnrecoverableOutOfMemory, match="whole-file declip.*commit limit") as raised:
        runner([], wav, tmp_path / "o.wav", "d", 2.0)
    assert memory_guard.is_unrecoverable_out_of_memory(raised.value)
    assert not calls
    for limit in (need * 2, None):
        monkeypatch.setattr(batch_free_memory, "commit_limit_gb", lambda value=limit: value)
        runner([], wav, tmp_path / "o.wav", "d", 2.0)
    assert len(calls) == 2


def test_a_multichannel_whole_runner_is_not_refused_whole(monkeypatch, tmp_path):
    """The per-channel runner refuses per part (`declip_channels`), not at the whole file's need."""
    wav = tmp_path / "s.wav"
    sf.write(str(wav), np.zeros((800, 2), dtype=np.float32), 8000, subtype="FLOAT")
    monkeypatch.setattr(batch_free_memory, "commit_limit_gb", lambda: 0.0)
    calls = []
    run = cathar_declip_split.whole_file_reserved(lambda *a: calls.append(a), wav)
    run(1)
    assert calls == [(1,)]


def test_an_unreadable_input_is_never_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(batch_free_memory, "commit_limit_gb", lambda: 0.0)
    calls = []
    cathar_declip_split.whole_file_reserved(lambda: calls.append(1), tmp_path / "missing.wav", refuse=True)()
    assert calls == [1]


def _quick_retries(monkeypatch):
    monkeypatch.setattr(process_start, "nap", lambda *_a: True)
    monkeypatch.setattr(process_start, "wait_for_commit", lambda **_k: None)
    monkeypatch.setattr(process_start, "stopping", lambda: False)


def test_a_probe_that_cannot_start_fails_the_file(monkeypatch):
    """0xC0000142 past the retries is a start failure (`memory_guard.reraise_unrecoverable`), never a silent
    extraction without the gap fill."""
    _quick_retries(monkeypatch)
    done = subprocess.CompletedProcess([], process_start.DLL_INIT_FAILED, stdout=b"", stderr=b"")
    process_start.begin_file()
    with patch.object(audio_gaps.subprocess, "run", return_value=done), patch.object(audio_gaps, "log_msg"):
        with pytest.raises(RuntimeError, match="could not start") as raised:
            audio_gaps.gap_filter_args("x.mkv", stream="a:0")
    assert process_start.is_start_failure(raised.value)


def test_a_commitment_refused_popen_fails_the_file(monkeypatch):
    """Popen's WinError 1455 past the retries fails the file too."""
    _quick_retries(monkeypatch)
    error = OSError(12, "paging file is too small")
    error.winerror = process_start.COMMITMENT_LIMIT
    with patch.object(audio_gaps.subprocess, "run", side_effect=error), patch.object(audio_gaps, "log_msg"):
        with pytest.raises(OSError) as raised:
            audio_gaps.gap_filter_args("x.mkv", stream="a:0")
    assert raised.value is error


def test_a_timeout_or_a_genuine_failure_still_warns(monkeypatch):
    """A timeout and an ordinary exit status keep today's WARNING and plain extraction."""
    _quick_retries(monkeypatch)
    for kwargs in (
        dict(side_effect=subprocess.TimeoutExpired("ffprobe", 1)),
        dict(return_value=subprocess.CompletedProcess([], 1, stdout=b"", stderr=b"bad\n")),
    ):
        with patch.object(audio_gaps.subprocess, "run", **kwargs), patch.object(audio_gaps, "log_msg") as log:
            assert audio_gaps.gap_filter_args("x.mkv", stream="a:0") == []
        assert "WARNING" in log.call_args.args[0]
