"""The use-site path checks of `modules/work_paths.py` and the sinks that call them (the third v1.5.1 Sonar pass)."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from modules import analysis_timeline, preset_render, two_pass_presets, wav_rf64, work_paths
from modules.config import CONFIG_ENV
from tests.unit.two_pass_fakes import load_child_config


@pytest.mark.parametrize("value", ["", "-x", "--help"])
def test_an_empty_or_option_shaped_value_is_refused(value):
    with pytest.raises(ValueError):
        work_paths.not_option(value)


def test_absolute_resolves_a_relative_path_and_refuses_an_option():
    assert work_paths.absolute("a.wav") == os.path.abspath("a.wav")
    with pytest.raises(ValueError):
        work_paths.absolute("-i")


def test_inside_passes_a_contained_path_and_refuses_one_outside(tmp_path):
    assert work_paths.inside(tmp_path / "a" / "b.wav", tmp_path) == (tmp_path / "a" / "b.wav").resolve()
    assert work_paths.inside(tmp_path, tmp_path) == tmp_path.resolve()
    with pytest.raises(ValueError):
        work_paths.inside(tmp_path / ".." / "elsewhere.wav", tmp_path)


def test_ffprobe_reads_the_source_as_an_absolute_path(monkeypatch):
    seen = []

    def fake(cmd, timeout):
        seen.append(cmd[-1])
        return json.dumps({"streams": [{"channels": 2, "duration": "1.0"}], "format": {}}).encode()

    monkeypatch.setattr(subprocess, "check_output", fake)
    assert wav_rf64._probe_seconds_channels("tape.wav", "ffprobe") == (1.0, 2)
    assert seen == ["file:" + os.path.abspath("tape.wav")]


def test_an_option_shaped_source_is_never_probed_and_takes_rf64(monkeypatch):
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: pytest.fail("probed"))
    assert wav_rf64.ffmpeg_rf64_args("-i", 44100, "ffprobe") == wav_rf64.RF64_AUTO_ARGS


def _timeline(tmp_path, analysis):
    render = tmp_path / "two_pass" / "group_00"
    render.mkdir(parents=True)
    document = {"analysis": str(analysis), "segments": str(tmp_path / "vhs_segments.json"), "pieces": [[0, 10, 0]]}
    (render / analysis_timeline.FILE_NAME).write_text(json.dumps(document), encoding="utf-8")
    return render / analysis_timeline.FILE_NAME


def test_a_timeline_naming_a_file_outside_the_work_folder_is_not_read(tmp_path):
    outside = tmp_path.parent / "elsewhere.npz"
    assert analysis_timeline.load(_timeline(tmp_path, outside)) is None


def test_a_timeline_too_near_the_root_is_not_read(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("timeline.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(Path, "resolve", lambda self: Path("C:/timeline.json") if os.name == "nt" else Path("/timeline.json"))
    assert analysis_timeline.load("timeline.json") is None


def test_a_timeline_reads_its_files_inside_the_work_folder(tmp_path):
    np.savez(tmp_path / analysis_timeline.ANALYSIS_NAME, meta=np.asarray([44100, 4410, 2]), centres=np.asarray([1.0]))
    segments = json.dumps({"rate": 44100, "scenes": [{"start": 0}]})
    (tmp_path / analysis_timeline.SEGMENTS_NAME).write_text(segments, encoding="utf-8")
    document = json.loads(_timeline(tmp_path, tmp_path / "elsewhere.npz").read_text(encoding="utf-8"))
    timeline = analysis_timeline._read(document, tmp_path, tmp_path)
    assert timeline.rate == 44100
    assert timeline.pieces == [(0, 10, 0)]


def test_read_result_takes_a_render_inside_the_preset_folder_only(tmp_path):
    preset = tmp_path / "preset_a"
    preset.mkdir()
    (tmp_path / "out.wav").write_bytes(b"x")
    (preset / two_pass_presets.RESULT_NAME).write_text(str(tmp_path / "out.wav"), encoding="utf-8")
    assert two_pass_presets.read_result(preset) is None
    (preset / "r.wav").write_bytes(b"x")
    (preset / two_pass_presets.RESULT_NAME).write_text(str(preset / "r.wav"), encoding="utf-8")
    assert two_pass_presets.read_result(preset) == (preset / "r.wav").resolve()


def test_read_result_refuses_an_empty_record(tmp_path):
    (tmp_path / two_pass_presets.RESULT_NAME).write_text("", encoding="utf-8")
    assert two_pass_presets.read_result(tmp_path) is None


def _child(monkeypatch, tmp_path, rendered):
    from modules import batch_parent, two_pass

    load_child_config(monkeypatch, two_pass_presets.write_overlay(tmp_path, {}, {}))
    monkeypatch.setattr(batch_parent, "start_watchdog", lambda _stop: None)
    monkeypatch.setattr(
        two_pass, "render", lambda source, out_dir, engine, strategy, duration: rendered.append(out_dir) or out_dir / "r.wav"
    )
    two_pass_presets.dump_strategy({"mode": "x"}, tmp_path / two_pass_presets.STRATEGY_NAME)


def test_the_preset_child_renders_into_the_folder_its_overlay_names(monkeypatch, tmp_path):
    rendered, folder = [], tmp_path / "two_pass" / "preset"
    folder.mkdir(parents=True)
    _child(monkeypatch, folder, rendered)
    argv = [str(tmp_path / "s.wav"), str(folder), "cathar", str(folder / two_pass_presets.STRATEGY_NAME), ""]
    assert preset_render.main(argv) == 0
    assert rendered == [folder.resolve()]
    assert (folder / two_pass_presets.RESULT_NAME).read_text(encoding="utf-8") == str((folder / "r.wav").resolve())


def test_the_preset_child_refuses_a_folder_outside_its_overlay_s(monkeypatch, tmp_path, capsys):
    rendered = []
    (tmp_path / "preset").mkdir()
    _child(monkeypatch, tmp_path / "preset", rendered)
    argv = ["s.wav", str(tmp_path), "cathar", str(tmp_path / "preset" / two_pass_presets.STRATEGY_NAME), ""]
    assert preset_render.main(argv) == 2
    assert rendered == []
    assert "preset folder" in capsys.readouterr().err


def test_the_preset_child_refuses_a_source_outside_the_job(monkeypatch, tmp_path, capsys):
    rendered, folder = [], tmp_path / "job" / "two_pass" / "preset"
    folder.mkdir(parents=True)
    _child(monkeypatch, folder, rendered)
    argv = [str(tmp_path / "s.wav"), str(folder), "cathar", str(folder / two_pass_presets.STRATEGY_NAME), ""]
    assert preset_render.main(argv) == 2
    assert rendered == []
    assert "outside" in capsys.readouterr().err


def test_the_preset_child_refuses_an_unknown_engine(monkeypatch, tmp_path, capsys):
    rendered, folder = [], tmp_path / "two_pass" / "preset"
    folder.mkdir(parents=True)
    _child(monkeypatch, folder, rendered)
    argv = [str(tmp_path / "s.wav"), str(folder), "../elsewhere", str(folder / two_pass_presets.STRATEGY_NAME), ""]
    assert preset_render.main(argv) == 2
    assert rendered == []
    assert "unknown engine" in capsys.readouterr().err


def test_the_preset_child_refuses_a_missing_overlay(monkeypatch, tmp_path):
    from modules import batch_parent

    monkeypatch.delenv(CONFIG_ENV, raising=False)
    monkeypatch.setattr(batch_parent, "start_watchdog", lambda _stop: None)
    assert preset_render.main(["s.wav", str(tmp_path), "cathar", str(tmp_path / "s.json"), ""]) == 2


def test_the_mains_replay_reads_a_csv_inside_the_allowed_roots_only(tmp_path, capsys):
    from scripts import replay_mains_family

    csv_path = tmp_path / "rates.csv"
    csv_path.write_text("cls,error\n", encoding="utf-8")
    replay_mains_family.main([str(csv_path)])
    assert "| class |" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        replay_mains_family.main(["-rates.csv"])


def test_the_line_jitter_probe_refuses_an_option_shaped_output(monkeypatch):
    import io
    import sys

    from scripts import hum_line_jitter

    monkeypatch.setattr(sys, "argv", ["hum_line_jitter", "-out.csv"])
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    with pytest.raises(SystemExit):
        hum_line_jitter.main()


def test_the_scene_count_refuses_an_option_shaped_listing(tmp_path):
    from scripts import confirm_presets_scenes as driver

    with pytest.raises(SystemExit):
        driver.listed("-listing.txt")
    listing = tmp_path / "videos.txt"
    listing.write_text("a.mkv\r\n\r\nb.mkv\n", encoding="utf-8")
    assert driver.listed(listing) == ["a.mkv", "b.mkv"]
