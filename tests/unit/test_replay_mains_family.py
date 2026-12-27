"""scripts/replay_mains_family: the `family` vote replayed on a MAINS_VOTE_RATES.csv's own readings."""

import sys
from unittest.mock import patch

import numpy as np

from scripts import replay_mains_family as replay

RATE = 44100

HEADER = "set,clip,sr,dur_s,crt,head,head_free,head_family,exc50,exc60,detect_family,cls,error\n"
ROWS = [
    "ia,a,44100,20,0.0,50.0,50.0,50,1.5,6.84,60,wrong_family,",
    "ia,b,44100,20,15734.0,120.0,120.0,60,6.55,6.3,50,wrong_family,",
    "ia,c,44100,20,15625.0,50.0,50.0,50,3.1,2.0,0,noise_fire,",
    "ia,d,44100,20,0.0,0.0,0.0,0,8.0,1.0,50,no_fire_missed,",
    "ia,e,44100,20,0.0,60.0,60.0,60,1.0,9.0,50,agree,",
    "ia,f,44100,20,0.0,60.0,60.0,60,1.0,9.0,60,agree,boom",
]


def _csv(tmp_path):
    path = tmp_path / "rates.csv"
    path.write_text(HEADER + "\n".join(ROWS) + "\n", encoding="utf-8")
    return path


def test_the_replay_tallies_each_class(tmp_path, capsys):
    """Wrong families are corrected, noise fires dropped, a missed hum stays unnotched, errored rows are skipped."""
    replay.main([str(_csv(tmp_path))])
    out = capsys.readouterr().out
    assert "| wrong_family | 0 | 2 | 0 |" in out
    assert "| noise_fire | 1 | 0 | 0 |" in out
    assert "| no_fire_missed | 1 | 0 | 0 |" in out
    assert "| agree | 0 | 0 | 1 |" in out


def test_audio_lookup_skips_holdouts_and_missing_clips(tmp_path):
    """A clip found by name is scanned; a holdout name or a missing file is not."""
    (tmp_path / "a.mkv").write_bytes(b"")
    (tmp_path / "v151_holdout_x.mkv").write_bytes(b"")
    assert replay._audio_for({"clip": "a"}, tmp_path) == tmp_path / "a.mkv"
    assert replay._audio_for({"clip": "v151_holdout_x"}, tmp_path) is None
    assert replay._audio_for({"clip": "zz"}, tmp_path) is None


def test_held_clips_are_skipped_in_any_case_and_any_path_part(tmp_path):
    """HeldOut, held_out and a holdout folder are all skipped; a clip name with glob characters is matched literally."""
    for name in ("HeldOut_1", "x_held_out", "V151_HOLDOUT"):
        (tmp_path / f"{name}.mkv").write_bytes(b"")
        assert replay._audio_for({"clip": name}, tmp_path) is None
    hidden = tmp_path / "Holdout_set"
    hidden.mkdir()
    (hidden / "b.mkv").write_bytes(b"")
    assert replay._audio_for({"clip": "b"}, hidden) is None
    (tmp_path / "c[1].mkv").write_bytes(b"")
    (tmp_path / "c1.mkv").write_bytes(b"")
    assert replay._audio_for({"clip": "c[1]"}, tmp_path) == tmp_path / "c[1].mkv"


class _Pool:
    """An in-process stand-in for ProcessPoolExecutor."""

    def __init__(self, max_workers, initializer):
        self.workers = max_workers
        initializer()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def map(self, func, items):
        return [func(item) for item in items]


def test_the_exact_mode_grades_the_scans_notch(tmp_path, capsys):
    """--audio scans each found clip with the real vote and grades it against detect_family."""
    (tmp_path / "a.mkv").write_bytes(b"")
    with (
        patch.object(replay, "ProcessPoolExecutor", _Pool),
        patch.object(replay, "_below_normal"),
        patch.object(replay, "_scan_notch", return_value=60.0),
    ):
        replay.main([str(_csv(tmp_path)), "--audio", str(tmp_path)])
    assert "| wrong_family | 0 | 1 | 0 |" in capsys.readouterr().out


def test_scan_notch_reads_the_clip_as_the_scan_does(tmp_path):
    """The clip is extracted by ffmpeg, read by the scan's reader, and voted with 'family'."""
    signal = np.zeros(RATE, dtype=np.float32)
    with (
        patch.object(replay.subprocess, "run") as run,
        patch.object(replay.filters, "_read_audio_for_analysis", return_value=(signal, RATE)),
        patch.object(replay.filters, "_detect_crt_flyback_notch", return_value=0.0),
        patch.object(replay.filters, "_detect_mains_buzz_notch", return_value=50.0) as vote,
        patch.object(replay.filters, "SCANNER_MAINS_VOTE", "head"),
    ):
        assert replay._scan_notch(tmp_path / "a.mkv") == 50.0
        assert replay.filters.SCANNER_MAINS_VOTE == "family"
    assert "pcm_f32le" in run.call_args.args[0]
    assert vote.called


def test_below_normal_lowers_the_priority():
    """The worker asks psutil for a lower priority."""
    with patch("psutil.Process") as process:
        replay._below_normal()
    assert process.return_value.nice.called


def test_below_normal_without_psutil_is_a_no_op():
    """No psutil, no change."""
    with patch.dict(sys.modules, {"psutil": None}):
        replay._below_normal()
