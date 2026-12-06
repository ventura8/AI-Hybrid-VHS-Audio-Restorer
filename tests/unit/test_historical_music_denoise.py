"""Tests for the two-stage U-Net wrapper (modules/historical_music_denoise.py), the tool venv mocked."""

import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from modules import historical_music_denoise as hist


def _provision(tmp_path):
    """A fake tool folder and model folder with every file the wrapper checks for."""
    tool, model = tmp_path / "tool", tmp_path / "model"
    hist.tool_python(tool).parent.mkdir(parents=True)
    hist.tool_python(tool).write_bytes(b"")
    (tool / hist.RUNNER.name).write_text("", encoding="utf-8")
    model.mkdir()
    for name in hist.MODEL_FILES:
        (model / name).write_bytes(b"")
    return tool, model


def test_missing_lists_what_is_not_provisioned(tmp_path):
    """An empty folder misses the interpreter first; a provisioned one misses nothing."""
    assert hist.missing(tmp_path / "none", tmp_path / "none")[0].endswith(hist.tool_python(tmp_path / "none").name)
    assert not hist.missing(*_provision(tmp_path))


def test_command_runs_the_runner_isolated(tmp_path):
    """The child runs the venv's interpreter with -I on the runner, input, output and model folder."""
    cmd = hist.command("in.wav", "out.wav", tmp_path, tmp_path / "m")
    assert cmd[1:] == ["-I", str(tmp_path / "run_denoise.py"), "in.wav", "out.wav", str(tmp_path / "m")]


def test_timeout_scales_with_length(tmp_path):
    """60 x the audio's length plus 600 s; an unreadable file gets the base."""
    sf.write(tmp_path / "a.wav", np.zeros(1000, np.float32), 1000)
    assert hist.timeout_for(tmp_path / "a.wav") == 660.0
    assert hist.timeout_for(tmp_path / "none.wav") == 600.0


def test_denoise_unprovisioned_returns_none(tmp_path):
    """No venv, no output."""
    assert hist.denoise(tmp_path / "in.wav", tmp_path, tmp_path / "none", tmp_path / "none") is None


def test_denoise_publishes_the_childs_output(tmp_path):
    """The child writes the partial; the wrapper publishes it as the target."""
    tool, model = _provision(tmp_path)
    sf.write(tmp_path / "in.wav", np.zeros(100, np.float32), 1000)

    def child(cmd, **_kwargs):
        Path(cmd[4]).write_bytes(b"audio")
        return subprocess.CompletedProcess(cmd, 0)

    with patch.object(hist.subprocess, "run", side_effect=child) as run:
        out = hist.denoise(tmp_path / "in.wav", tmp_path / "out", tool, model)
    assert out.read_bytes() == b"audio"
    assert run.call_args.kwargs["check"] is True


def test_denoise_or_falls_back(tmp_path):
    """A failed child or an absent tool runs the fallback; a result is returned as it is."""
    failure = subprocess.CalledProcessError(1, ["python"])
    with patch.object(hist, "denoise", side_effect=failure):
        assert hist.denoise_or(tmp_path / "in.wav", tmp_path, lambda: "fallback") == "fallback"
    with patch.object(hist, "denoise", return_value=None):
        assert hist.denoise_or(tmp_path / "in.wav", tmp_path, lambda: "fallback") == "fallback"
    with patch.object(hist, "denoise", return_value=Path("done.wav")):
        assert hist.denoise_or(tmp_path / "in.wav", tmp_path, lambda: "fallback") == Path("done.wav")


def test_tool_python_follows_the_platform(tmp_path):
    """Scripts\\python.exe on Windows, bin/python elsewhere."""
    with patch.object(hist.sys, "platform", "linux"):
        assert hist.tool_python(tmp_path) == tmp_path / ".venv" / "bin" / "python"
    with patch.object(hist.sys, "platform", "win32"):
        assert hist.tool_python(tmp_path) == tmp_path / ".venv" / "Scripts" / "python.exe"
