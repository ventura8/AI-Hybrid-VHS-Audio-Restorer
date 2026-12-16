"""Native plateau verdicts with failed probes, incomplete mappings and runs across adjacent blocks."""

import errno
import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from modules import audio_gaps, clip_native, declip_threshold, process_start


@pytest.fixture(name="registered")
def _registered(tmp_path, monkeypatch):
    source, wav = tmp_path / "source.mkv", tmp_path / "extracted.wav"
    source.touch()
    sf.write(wav, np.ones(800), 8000, subtype="FLOAT")
    monkeypatch.setattr(clip_native, "default_audio_stream", lambda _path: 2)
    monkeypatch.setattr(clip_native, "_VERDICTS", {})
    clip_native.register(wav, source)
    return wav, source


@pytest.fixture(name="mapped")
def _mapped(registered, monkeypatch):
    monkeypatch.setattr(clip_native, "_probe", lambda *_args: ("flac", 1, 8000, 0.0))
    monkeypatch.setattr(clip_native, "decode_channel", lambda *_args: np.zeros(800, dtype=np.float32))
    return registered


@pytest.mark.parametrize("retry", [None, 2])
def test_unknown_default_never_selects_the_first_track(mapped, monkeypatch, retry):
    wav, source = mapped
    monkeypatch.setattr(clip_native, "default_audio_stream", Mock(side_effect=[None, retry]))
    clip_native.register(wav, source)
    read = Mock(side_effect=lambda _wav, _source, stream: stream == 2)
    monkeypatch.setattr(clip_native, "_read_verdict", read)
    assert clip_native.native_clipped(wav) is (None if retry is None else True)
    assert read.call_count == int(retry is not None)


@pytest.mark.parametrize("fields", [{}, {"stream": []}, {"stream": -1}, {"stream": True}])
def test_bad_stream_field_falls_back(mapped, fields):
    wav, source = mapped
    entry = {"source": str(source), **clip_native._identity(source), **fields}
    clip_native.sidecar(wav).write_text(json.dumps(entry), encoding="utf-8")
    assert clip_native.native_clipped(wav) is None


def test_verdict_uses_the_identity_already_checked(mapped, monkeypatch):
    wav, source = mapped
    identity = Mock(side_effect=[clip_native._identity(source), FileNotFoundError()])
    monkeypatch.setattr(clip_native, "_identity", identity)
    assert clip_native.native_clipped(wav) is False
    identity.assert_called_once()


def test_empty_decode_falls_back_and_can_be_retried(mapped, monkeypatch):
    wav, _source = mapped
    monkeypatch.setattr(clip_native, "decode_channel", Mock(side_effect=[np.zeros(0), np.zeros(800)]))
    assert clip_native.native_clipped(wav) is None
    assert clip_native.native_clipped(wav) is False


@pytest.mark.parametrize("step", ["default_audio_stream", "_probe", "decode_channel", "_identity"])
def test_commit_failure_escapes_native_fallback(mapped, monkeypatch, step):
    wav, source = mapped
    monkeypatch.setattr(clip_native, step, Mock(side_effect=_commit_error(monkeypatch)))
    with pytest.raises(OSError, match="commit exhausted"):
        if step == "default_audio_stream":
            clip_native.register(wav, source)
        else:
            clip_native.native_clipped(wav)


def _commit_error(monkeypatch):
    exc = OSError("commit exhausted")
    exc.winerror = process_start.COMMITMENT_LIMIT
    monkeypatch.setattr(process_start, "_file", [])
    return exc


@pytest.mark.parametrize("step", ["_probe", "decode_channel"])
def test_native_stderr_allocation_failure_escapes_count_fallback(mapped, monkeypatch, step):
    wav, _source = mapped
    error = subprocess.CalledProcessError(1, ["decoder"], output=b"", stderr=b"Out of memory")
    monkeypatch.setattr(clip_native, step, Mock(side_effect=error))
    with pytest.raises(subprocess.CalledProcessError) as caught:
        clip_native.native_clipped(wav)
    assert caught.value is error


def test_stream_selection_stderr_allocation_failure_is_fatal(monkeypatch):
    result = subprocess.CompletedProcess(["probe"], 1, stdout=b"", stderr=b"Out of memory")
    monkeypatch.setattr(audio_gaps.subprocess, "run", Mock(return_value=result))
    with pytest.raises(subprocess.CalledProcessError):
        audio_gaps.default_audio_stream("source")


@pytest.mark.parametrize("stdout", [b"", b"2,1,1\n"])
def test_stream_selection_checks_allocation_stderr_on_success(monkeypatch, stdout):
    result = subprocess.CompletedProcess(["probe"], 0, stdout=stdout, stderr=b"Out of memory")
    monkeypatch.setattr(audio_gaps.subprocess, "run", Mock(return_value=result))
    with pytest.raises(MemoryError, match="Out of memory"):
        audio_gaps.default_audio_stream("source")


@pytest.mark.parametrize("failed_step", ["probe", "decode"])
@pytest.mark.parametrize("empty", [False, True])
def test_native_checks_allocation_stderr_before_caching(registered, monkeypatch, failed_step, empty):
    wav, _source = registered
    metadata = b'{"streams":[{"codec_name":"flac","channels":1,"sample_rate":"8000"}]}'
    partial = np.zeros(20, dtype="<f4").tobytes()
    probe = subprocess.CompletedProcess(["probe"], 0, stdout=metadata, stderr=b"")
    decode = subprocess.CompletedProcess(["decode"], 0, stdout=partial, stderr=b"")
    failed = probe if failed_step == "probe" else decode
    failed.stderr = b"Out of memory"
    if empty:
        failed.stdout = b""
    monkeypatch.setattr(clip_native.subprocess, "run", Mock(side_effect=[probe, decode]))
    with pytest.raises(MemoryError, match="Out of memory"):
        clip_native.native_clipped(wav)
    assert not clip_native._VERDICTS


def test_successful_commands_keep_ordinary_diagnostics(registered, monkeypatch):
    wav, source = registered
    metadata = b'{"streams":[{"codec_name":"flac","channels":1,"sample_rate":"8000"}]}'
    replies = [subprocess.CompletedProcess([], 0, stdout=data, stderr=b"warning") for data in (b"2,1,1\n", metadata, bytes(3200))]
    monkeypatch.setattr(clip_native.subprocess, "run", Mock(side_effect=replies))
    assert audio_gaps.default_audio_stream(source) == 2
    assert clip_native.native_clipped(wav) is False


def test_threshold_measurement_never_falls_back_on_commit_failure(monkeypatch):
    error = _commit_error(monkeypatch)
    monkeypatch.setattr(declip_threshold, "measured_plateaus", Mock(side_effect=error))
    with pytest.raises(OSError, match="commit exhausted"):
        declip_threshold.channel_thresholds("source")


@pytest.mark.parametrize("wrapped", [False, True])
def test_threshold_propagates_enomem_without_a_diagnostic(monkeypatch, wrapped):
    error = OSError(errno.ENOMEM, "")
    if wrapped:
        cause, error = error, RuntimeError("measurement failed")
        error.__cause__ = cause
    monkeypatch.setattr(declip_threshold, "measured_plateaus", Mock(side_effect=error))
    with pytest.raises(type(error)) as caught:
        declip_threshold.channel_thresholds("source")
    assert caught.value is error


@pytest.mark.parametrize("step", ["_probe", "decode_channel"])
def test_native_enomem_without_a_diagnostic_escapes_count_fallback(mapped, monkeypatch, step):
    wav, _source = mapped
    error = OSError(errno.ENOMEM, "")
    monkeypatch.setattr(clip_native, step, Mock(side_effect=error))
    with pytest.raises(OSError) as caught:
        clip_native.native_clipped(wav)
    assert caught.value is error


def test_sidecar_read_cannot_hide_commit_failure(mapped, monkeypatch):
    wav, _source = mapped
    monkeypatch.setattr(Path, "read_text", Mock(side_effect=_commit_error(monkeypatch)))
    with pytest.raises(OSError, match="commit exhausted"):
        clip_native.native_clipped(wav)


@pytest.mark.parametrize("target", ["source", "wav", "sidecar"])
def test_resume_cannot_hide_commit_failure(mapped, monkeypatch, target):
    _, source = mapped
    wav = source.with_name("resumed.wav")
    wav.touch()
    failed = {"source": source, "wav": wav, "sidecar": clip_native.sidecar(wav)}[target]
    original, exc = Path.stat, _commit_error(monkeypatch)

    def stat(path, **kwargs):
        if path == failed:
            raise exc
        return original(path, **kwargs)

    monkeypatch.setattr(clip_native.config, "DECLIP_VERDICT", "plateau")
    monkeypatch.setattr(Path, "stat", stat)
    with pytest.raises(OSError, match="commit exhausted"):
        clip_native.on_resume(wav, source)
    assert process_start._file


def test_absent_optional_sidecar_in_work_dir_inherits_tape(mapped):
    wav, _source = mapped
    derived = wav.parent / ".temp_work_clip" / "group.wav"
    with clip_native.tape(wav):
        assert clip_native.native_clipped(derived) is False


def _rail(values, start, width):
    values[start - 3] = values[start + width + 2] = -0.1
    values[slice(start - 2, start)] = [0.2, 0.5]
    values[slice(start, start + width)] = 0.7
    values[slice(start + width, start + width + 2)] = [0.5, 0.2]


@pytest.mark.parametrize("block", [8, 11, 17])
def test_search_blocks_preserve_whole_array_run_bounds(monkeypatch, block):
    values = np.zeros(10 * block, dtype=np.float32)
    for boundary, before in enumerate((3, 2, 1, 0), start=1):
        start = boundary * block - before
        values[slice(start, start + 3)] = 0.7
    values[slice(5 * block - 2, 9 * block)] = 0.7
    values[-3:] = 0.7
    monkeypatch.setattr(declip_threshold, "BLOCK", block)
    assert list(declip_threshold._joined_runs(values)) == declip_threshold._raw_flat_runs(values)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("start, width, veto", [(270000, 420000, False), (510000, 420000, True), (490000, 220000, True)])
def test_shallow_edge_uses_both_full_width_probes(monkeypatch, start, width, veto, reverse):
    rate = 8000
    values = np.zeros(240 * rate, dtype=np.float32)
    _rail(values, 100, 6)
    _rail(values, 200, 6)
    values[slice(start - 3, start)] = [-0.1, 0.2, 0.6999]
    values[slice(start, start + width)] = 0.7
    if veto:
        values[start - width] = 0.6999
    if reverse:
        values = values[::-1]
    expected = declip_threshold.polarity_clipped(values, rate)
    assert expected is not veto
    monkeypatch.setattr(clip_native, "decode_channel", Mock(side_effect=np.split(values, 4)))
    monkeypatch.setattr(clip_native, "_probe", lambda *_args: ("flac", 1, rate, 0.0))
    assert clip_native._native_verdict("source", 2, len(values), rate) is expected


@pytest.mark.parametrize("width, extra, expected", [(6, 1, False), (4, 2, True)])
@pytest.mark.parametrize("sign", [1, -1])
def test_contiguous_blocks_count_a_crossing_once(monkeypatch, width, extra, expected, sign):
    rate = 8000
    values = np.zeros(240 * rate, dtype=np.float32)
    _rail(values, 60 * rate - width // 2, width)
    for index in range(extra):
        _rail(values, (index + 1) * rate, 6)

    def decode(_source, _stream, span, _channel):
        start, length = span
        return sign * values[slice(round(start * rate), round((start + length) * rate))]

    monkeypatch.setattr(clip_native, "decode_channel", decode)
    monkeypatch.setattr(clip_native, "_probe", lambda *_args: ("flac", 1, rate, 0.0))
    assert clip_native._native_verdict("source", 2, len(values), rate) is expected


def test_runs_either_side_of_a_gap_remain_separate(monkeypatch):
    values = np.zeros(200, dtype=np.float32)
    _rail(values, 30, 6)
    _rail(values, 97, 6)
    monkeypatch.setattr(clip_native, "decode_channel", Mock(side_effect=np.split(values, 2)))
    positive, _negative = clip_native._summaries("source", 2, [(0, 1), (2, 1)], 1, 100)
    assert [len(candidates) for _peak, _runs, candidates in positive] == [2, 1]


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("whole_windows", [0, 2])
def test_long_crossing_keeps_its_entering_slope(monkeypatch, sign, whole_windows):
    rate = 8000
    block = 2 * rate
    values = np.zeros(4 * block, dtype=np.float32)
    _rail(values, 100, 6)
    _rail(values, 200, 6)
    start = block - 4097
    values[slice(start - 3, start)] = [-0.1, 0.2, 0.5]
    values[slice(start, (whole_windows + 1) * block + 5)] = 0.7
    assert declip_threshold.polarity_clipped(values, rate)
    monkeypatch.setattr(clip_native, "decode_channel", Mock(side_effect=np.split(sign * values, 4)))
    spans = [(2 * index, 2) for index in range(4)]
    summaries = clip_native._summaries("source", 2, spans, 1, rate)[int(sign < 0)]
    assert sum(len(candidates) for _peak, _runs, candidates in summaries) == 3
    assert declip_threshold.summaries_clipped(summaries)


@pytest.mark.parametrize("before, width", [(41998, 42000), (2, 42000), (2, 980000), (-3, 480006)])
@pytest.mark.parametrize("reverse", [False, True])
def test_long_crossing_with_a_held_step_matches_the_whole_array(monkeypatch, before, width, reverse):
    rate = 8000
    block = 60 * rate
    values = np.zeros(4 * block, dtype=np.float32)
    _rail(values, 100, 6)
    _rail(values, 200, 6)
    start = block - before
    values[slice(start - 3, start)] = [-0.1, 0.2, 0.2]
    values[slice(start, start + width)] = 0.7
    if reverse:
        values = values[::-1]
    assert declip_threshold.polarity_clipped(values, rate)
    monkeypatch.setattr(clip_native, "decode_channel", Mock(side_effect=np.split(values, 4)))
    monkeypatch.setattr(clip_native, "_probe", lambda *_args: ("flac", 1, rate, 0.0))
    assert clip_native._native_verdict("source", 2, len(values), rate)
