"""The control-curve cell census (`scripts/control_cell_census.py`) on a synthetic pass 1."""

import json
from types import SimpleNamespace

import numpy as np

from modules import control_curves
from scripts import confirm_presets_plumbing as plumbing
from scripts import control_cell_census as census


def _analysis(rows=40):
    floor = np.full((rows, 3), -60.0)
    half = rows // 2
    floor[half:] = -20.0
    data = {"floor_db": floor, "level_db": np.full(rows, -20.0), "route": np.where(np.arange(rows) < 10, 0.0, 1.0)}
    return SimpleNamespace(rate=44100, hop=4410, count=rows, centres=np.array([500.0, 4000.0, 10000.0]), rows=data)


def _mods(monkeypatch, scenes=2):
    mods = census._modules()
    monkeypatch.setattr(mods["vhs_analysis"], "analyse", lambda *_args: _analysis())
    monkeypatch.setattr(mods["vhs_segments"], "segment", lambda *_args: SimpleNamespace(scenes=[0] * scenes))
    return mods


def test_a_tape_counts_every_row_once_under_each_binning(monkeypatch, tmp_path):
    found = census.census_of(tmp_path / "a.wav", tmp_path, _mods(monkeypatch))
    assert (found["scenes"], found["rows"]) == (2, 40)
    for name in census.BINNINGS:
        assert sum(found[name].values()) == 40
        assert all(key.split(".")[0] in control_curves.ROUTES for key in found[name])


def test_totals_sum_the_tapes_and_cells_order_by_frames():
    tape = {"scenes": 1, "rows": 5, "relative": {"speech.loud": 3, "music.faint": 2}, "ear": {"speech.loud": 5}}
    total = census.totals({"a": tape, "b": tape})
    assert total == {"scenes": 2, "rows": 10, "relative": {"speech.loud": 6, "music.faint": 4}, "ear": {"speech.loud": 10}}
    assert census.ordered_cells({"music.faint": 4, "speech.loud": 6, "silence.loud": 6}, control_curves.CELLS) == [
        "silence.loud",
        "speech.loud",
        "music.faint",
    ]


def test_extract_runs_ffmpeg_once(monkeypatch, tmp_path):
    calls = []

    def fake_run(command, check, timeout):
        calls.append(command)
        assert check
        assert timeout > 0
        (tmp_path / "t" / "audio.tmp.wav").write_bytes(b"x" * 2048)

    monkeypatch.setattr(census.subprocess, "run", fake_run)
    wav = tmp_path / "t" / "audio.wav"
    assert (census.extract(tmp_path / "v.mkv", wav, "ffmpeg"), census.extract(tmp_path / "v.mkv", wav, "ffmpeg")) == (wav, wav)
    assert len(calls) == 1
    assert calls[0][0] == "ffmpeg"
    assert "pcm_f32le" in calls[0]


def test_main_writes_the_markdown_and_the_json(monkeypatch, tmp_path, capsys):
    mods = _mods(monkeypatch, scenes=1)
    monkeypatch.setattr(census, "_modules", lambda: mods)
    monkeypatch.setattr(census, "low_priority", lambda: None)
    monkeypatch.setattr(census, "extract", lambda _video, wav, _ffmpeg: wav)
    monkeypatch.setattr(plumbing.shutil, "which", lambda name: f"/bin/{name}")
    tapes = tmp_path / "tapes.json"
    tapes.write_text(json.dumps({"gold_x": str(tmp_path / "x.mkv")}), encoding="utf-8")
    md, js = tmp_path / "c.md", tmp_path / "c.json"
    argv = ["--tapes", str(tapes), "--work", str(tmp_path / "w"), "--md", str(md), "--json", str(js)]
    assert census.main(argv) == 0
    text = md.read_text(encoding="utf-8")
    assert (bool(text.startswith("# Control-Curve Cell Census")), ("## gold_x" in text)) == (True, True)
    assert "| relative |" in text
    saved = json.loads(js.read_text(encoding="utf-8"))
    assert (saved["total"]["rows"], saved["tapes"]["gold_x"]["scenes"], ("gold_x: 1 scene(s), 40 rows" in capsys.readouterr().out)) == (
        40,
        1,
        True,
    )


def test_low_priority_hides_the_gpu_and_lowers_the_priority(monkeypatch):
    process = SimpleNamespace(nice=lambda value: seen.append(value))
    seen = []
    fake = SimpleNamespace(Process=lambda: process, BELOW_NORMAL_PRIORITY_CLASS=16384)
    monkeypatch.setattr(census, "import_module", lambda _name: fake)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    census.low_priority()
    assert census.os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert seen == [16384]
