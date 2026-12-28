"""Parsing of `scripts/check_two_pass_identity.py` (renders are the caller's)."""

import sys
from pathlib import Path
from types import SimpleNamespace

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
    assert match
    assert "0.0" in detail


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


def test_each_render_gets_an_emptied_copy_of_the_clip(tmp_path):
    clip = tmp_path / "a.mkv"
    clip.write_bytes(b"tape")
    (tmp_path / "a_Auto_Cleaned.mkv").write_bytes(b"an older output")
    folder = tmp_path / "out"
    stale = folder / "clip"
    stale.mkdir(parents=True)
    (stale / "a_Auto_Cleaned.mkv").write_bytes(b"stale")
    own = ident._own_copy(clip, folder)
    assert own.read_bytes() == b"tape"
    assert [path.name for path in own.parent.iterdir()] == ["a.mkv"]
    assert ident._find_cleaned(own, folder) is None


@pytest.mark.parametrize(
    ("base", "cand", "detail"),
    [
        ({"status": 1, "timing": {}}, {"status": 0, "timing": {}}, "a render failed"),
        ({"status": 0, "timing": {"pass 1": 1.0}}, {"status": 0, "timing": {}}, "only one side ran two-pass"),
    ],
)
def test_a_failed_or_skipped_render_is_never_a_match(base, cand, detail):
    assert ident._verdict(base, cand) == (False, detail)


def _app_run(tmp_path, monkeypatch, checkout):
    """`_run_app` on a clip of `tmp_path` with the subprocess recorded; returns the commands."""
    calls = []
    monkeypatch.setattr(ident.subprocess, "run", lambda command, **_kwargs: calls.append(command) or SimpleNamespace(returncode=0))
    args = SimpleNamespace(python=Path(sys.executable))
    status = ident._run_app(args, checkout, tmp_path / "a.mkv", tmp_path / "run.log")
    return status, calls


def test_the_app_runs_from_a_checkout_inside_an_allowed_root(tmp_path, monkeypatch):
    status, calls = _app_run(tmp_path, monkeypatch, tmp_path)
    assert status == 0
    assert calls[0][1:] == [str(tmp_path.resolve() / ident.APP), str((tmp_path / "a.mkv").resolve()), "--no-pause"]


def test_a_checkout_outside_the_allowed_roots_is_refused(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="checkout must lie inside"):
        _app_run(tmp_path, monkeypatch, Path(tmp_path.anchor))
