"""The output-neutral rewrites of the second v1.5.1 Sonar pass."""

import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import signal as scipy_signal

from modules import preset_render, sync, tape_context, two_pass_search
from scripts import learn_control_table as learn


def test_every_smoothed_block_holds_a_full_window_and_matches_the_whole_map():
    num_frames, max_ref = 300, 299.0

    def warp(grid):
        return np.sqrt(np.asarray(grid, dtype=float) + 1.0)

    whole = scipy_signal.savgol_filter(warp(sync._warp_grid_block(0, num_frames, num_frames, max_ref)), sync.SAVGOL_WINDOW, 3)
    for start in range(0, num_frames, 7):
        stop = min(num_frames, start + 7)
        lo, hi = sync._smoothing_span(start, stop, num_frames)
        assert hi - lo >= sync.SAVGOL_WINDOW
        block = sync._warp_map_block(warp, start, stop, num_frames, max_ref)
        np.testing.assert_allclose(block, whole[start:stop], rtol=0, atol=1e-9)


def test_unity_gain_returns_the_input_and_any_other_gain_scales(monkeypatch, tmp_path):
    monkeypatch.setattr(tape_context, "input_gain", lambda: 1.0)
    assert tape_context.scaled_input("in.wav", tmp_path / "out") == "in.wav"
    copied = []
    monkeypatch.setattr(tape_context, "input_gain", lambda: 1.0 + 1e-9)
    monkeypatch.setattr(tape_context, "_input_key", lambda _wav: "key")
    monkeypatch.setattr(tape_context.wav_blocks, "copy_float", lambda src, dst, gain: (copied.append(gain), Path(dst).write_bytes(b"x")))
    target = tape_context.scaled_input("in.wav", tmp_path / "out")
    assert target.is_file()
    assert copied == [1.0 + 1e-9]


def test_run_repeats_passes_until_none_moves(monkeypatch):
    calls = iter([True, True, False])
    monkeypatch.setattr(two_pass_search, "_one_pass", lambda _search, _state: next(calls))
    state = two_pass_search.run(object(), "start.wav", "verdict")
    assert state.path == "start.wav"
    assert next(calls, None) is None


def test_the_work_root_comes_from_the_option_then_the_environment_then_the_fallback(monkeypatch):
    monkeypatch.delenv(learn.WORK_ROOT_ENV, raising=False)
    assert learn.default_roots() == (Path("D:/ai_restore_work"), learn.ASSETS_ROOT)
    monkeypatch.setenv(learn.WORK_ROOT_ENV, "E:/work")
    assert learn.default_roots()[0] == Path("E:/work")
    assert learn.default_roots("F:/other")[0] == Path("F:/other")


def test_main_searches_the_work_root_option(monkeypatch, tmp_path, capsys):
    seen = []
    monkeypatch.setattr(learn, "find_results", lambda roots: seen.extend(roots) or [])
    assert learn.main(["--work-root", str(tmp_path)]) == 0
    assert seen[0] == tmp_path
    assert "0 result file(s)" in capsys.readouterr().out


def test_preset_render_refuses_a_wrong_argument_count(capsys):
    assert preset_render.main(["a"]) == 2
    assert "usage" in capsys.readouterr().err
    assert preset_render._duration(" ") is None
    assert preset_render._duration("2.5") == 2.5


def test_preset_render_as_a_script_exits_with_main_s_status(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["preset_render"])
    monkeypatch.delitem(sys.modules, "modules.preset_render", raising=False)
    with pytest.raises(SystemExit) as stop:
        runpy.run_module("modules.preset_render", run_name="__main__")
    assert stop.value.code == 2
