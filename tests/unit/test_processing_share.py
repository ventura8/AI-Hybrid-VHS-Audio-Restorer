"""Two-pass job-share wrappers around pre-conditioning and the neural pair."""

from pathlib import Path
from unittest.mock import Mock

from modules import processing, processing_job_share
from modules import two_pass_stage_share as share


def _wav(path, data=b"wav"):
    path = Path(path)
    path.write_bytes(data)
    return path


def test_inactive_share_runs_precondition_without_storing(tmp_path, monkeypatch):
    produced = _wav(tmp_path / "pre.wav")
    monkeypatch.setattr(processing, "_precondition_now", Mock(return_value=produced))
    out = processing_job_share.shared_precondition(tmp_path / "in.wav", produced, {}, {}, 1.0)
    assert out == produced
    processing._precondition_now.assert_called_once()


def test_precondition_share_reuses_the_stored_file(tmp_path, monkeypatch):
    source = _wav(tmp_path / "in.wav", b"source")
    dest = tmp_path / "pre.wav"
    calls = []

    def produce(*_args):
        calls.append(1)
        dest.write_bytes(b"clean")
        return dest

    monkeypatch.setattr(processing, "_precondition_now", produce)
    with share.job(tmp_path):
        first = processing_job_share.shared_precondition(source, dest, {"hp": 80}, {}, 1.0)
        dest.write_bytes(b"changed")
        second = processing_job_share.shared_precondition(source, dest, {"hp": 80}, {}, 1.0)
    assert first == dest
    assert second.read_bytes() == b"clean"
    assert calls == [1]


def test_neural_share_stores_then_reuses_copied_sides(tmp_path, monkeypatch):
    source = _wav(tmp_path / "in.wav", b"in")
    surgical = _wav(tmp_path / "surgical.wav", b"surg")
    denoised = _wav(tmp_path / "denoised.wav", b"den")
    calls = []

    def produce(*_args):
        calls.append(1)
        return surgical, denoised

    monkeypatch.setattr(processing, "_neural_output_now", produce)
    flags = {"spectral_denoise": False}
    with share.job(tmp_path):
        first = processing_job_share.shared_neural(source, tmp_path / "a", 1.0, "m", {}, flags)
        second_dir = tmp_path / "b"
        second_dir.mkdir()
        second = processing_job_share.shared_neural(source, second_dir, 1.0, "m", {}, flags)
    assert first == (surgical, denoised)
    assert second[0].read_bytes() == b"surg"
    assert second[1].read_bytes() == b"den"
    assert calls == [1]


def test_neural_share_keeps_the_input_path_when_a_side_is_the_source(tmp_path, monkeypatch):
    source = _wav(tmp_path / "in.wav", b"in")
    denoised = _wav(tmp_path / "denoised.wav", b"den")
    monkeypatch.setattr(processing, "_neural_output_now", lambda *_a: (source, denoised))
    with share.job(tmp_path):
        processing_job_share.shared_neural(source, tmp_path, 1.0, "m", {}, {})
        hit_dir = tmp_path / "hit"
        hit_dir.mkdir()
        hit = processing_job_share.shared_neural(source, hit_dir, 1.0, "m", {}, {})
    assert hit[0] == source
    assert hit[1].read_bytes() == b"den"


def test_neural_share_does_not_store_a_warned_render(tmp_path, monkeypatch):
    source = _wav(tmp_path / "in.wav", b"in")
    surgical = _wav(tmp_path / "surgical.wav", b"surg")
    calls = []

    def produce(*_args):
        calls.append(1)
        processing.log_msg("warned", level="WARNING")
        return surgical, surgical

    monkeypatch.setattr(processing, "_neural_output_now", produce)
    with share.job(tmp_path):
        processing_job_share.shared_neural(source, tmp_path / "a", 1.0, "m", {}, {})
        processing_job_share.shared_neural(source, tmp_path / "b", 1.0, "m", {}, {})
    assert calls == [1, 1]


def test_neural_output_uses_the_share_when_a_job_is_open(tmp_path, monkeypatch):
    source = _wav(tmp_path / "in.wav", b"in")
    pair = (_wav(tmp_path / "s.wav", b"s"), _wav(tmp_path / "d.wav", b"d"))
    monkeypatch.setattr(processing, "_neural_output_now", Mock(return_value=pair))
    flags = dict.fromkeys(processing.NEURAL_FLAGS, False)
    with share.job(tmp_path):
        first = processing._neural_output(source, tmp_path / "one", 1.0, "m", {}, flags)
        hit_dir = tmp_path / "two"
        second = processing._neural_output(source, hit_dir, 1.0, "m", {}, flags)
    assert first == pair
    assert second[0].read_bytes() == b"s"
    processing._neural_output_now.assert_called_once()


def test_restore_neural_misses_on_a_non_dict_or_missing_side(tmp_path):
    source = _wav(tmp_path / "in.wav")
    with share.job(tmp_path):
        share.store_value("neural", "bad", ["not", "a", "dict"])
        assert processing_job_share._restore_neural(share, "bad", source, tmp_path) is None
        share.store_value("neural", "half", {"surgical": "missing", "denoised": "input"})
        assert processing_job_share._restore_neural(share, "half", source, tmp_path) is None


def test_neural_side_returns_none_when_the_named_file_is_absent(tmp_path):
    source = _wav(tmp_path / "in.wav")
    with share.job(tmp_path):
        assert processing_job_share._neural_side(share, "k", "surgical", source, tmp_path, "surgical") is None
