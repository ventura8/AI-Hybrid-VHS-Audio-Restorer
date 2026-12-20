"""Parsing of `scripts/check_two_pass_identity.py` (renders are the caller's)."""

from pathlib import Path

import pytest

from scripts import check_two_pass_identity as ident


def test_parse_args_reads_baseline_clips_and_out(tmp_path):
    args = ident.parse_args(
        ["--baseline", str(tmp_path / "base"), "--clips", str(tmp_path / "a.mkv"), str(tmp_path / "b.mkv"), "--out", str(tmp_path / "out")]
    )
    assert args.baseline == tmp_path / "base"
    assert args.clips == [tmp_path / "a.mkv", tmp_path / "b.mkv"]
    assert args.out == tmp_path / "out"
    assert args.mode == "auto"


def test_parse_args_requires_baseline_clips_and_out():
    with pytest.raises(SystemExit):
        ident.parse_args([])


def test_timing_reads_step_and_total_lines(tmp_path):
    log = tmp_path / "run.log"
    log.write_text(
        "    [Two-pass] Timing: incumbent render 289.0 s\n  [Two-pass] Timing total: incumbent gate 151.0 s over 4\n",
        encoding="utf-8",
    )
    assert ident._timing(log) == {"incumbent render": 289.0, "incumbent gate": 151.0}


def test_same_audio_matches_identical_wavs(tmp_path):
    import numpy as np
    import soundfile as sf

    wav = tmp_path / "a.wav"
    sf.write(str(wav), np.zeros((8, 1), dtype=np.float32), 8000, subtype="FLOAT")
    match, detail = ident._same_audio(wav, wav)
    assert match and "0.0" in detail


def test_same_audio_reports_a_missing_file():
    assert ident._same_audio(None, Path("x.wav")) == (False, "missing output")


def test_timing_missing_log_is_empty(tmp_path):
    assert ident._timing(tmp_path / "missing.log") == {}


def test_parse_args_reads_mode_and_python(tmp_path):
    args = ident.parse_args(
        [
            "--baseline",
            str(tmp_path / "base"),
            "--clips",
            str(tmp_path / "a.wav"),
            "--out",
            str(tmp_path / "out"),
            "--mode",
            "cathar",
            "--python",
            str(tmp_path / "python.exe"),
        ]
    )
    assert args.mode == "cathar"
    assert args.python == tmp_path / "python.exe"
