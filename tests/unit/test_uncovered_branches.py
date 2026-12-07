"""The branches that used to sit behind coverage pragmas: the duration probe, the separation failure, the banner."""

import subprocess
from unittest.mock import MagicMock, patch

import pytest

import modules.processing
import modules.ui


def test_video_duration_is_read_from_ffprobe():
    with patch("modules.processing.subprocess.check_output", return_value=b"12.5\n") as probe:
        assert modules.processing.get_video_duration_sec("clip.mp4") == pytest.approx(12.5)
    assert probe.call_args.args[0][-1] == "clip.mp4"


@pytest.mark.parametrize(
    "failure",
    [subprocess.TimeoutExpired("ffprobe", 60), subprocess.CalledProcessError(1, "ffprobe")],
)
def test_video_duration_is_unknown_when_the_probe_fails(failure):
    with patch("modules.processing.subprocess.check_output", side_effect=failure):
        assert modules.processing.get_video_duration_sec("clip.mp4") is None


def test_video_duration_is_unknown_when_ffprobe_prints_no_number():
    with patch("modules.processing.subprocess.check_output", return_value=b"N/A\n"):
        assert modules.processing.get_video_duration_sec("clip.mp4") is None


def test_separation_failure_is_logged_and_reraised(tmp_path):
    failure = RuntimeError("separator crashed")
    with (
        patch("modules.processing._verify_separation_output", return_value=(None, None)),
        patch("modules.processing._denoise_chunking.reservation_gb", return_value=0.0),
        patch("modules.processing._model_fetcher", return_value=MagicMock()),
        patch("modules.processing._stem_chunking.separate", side_effect=failure),
        patch("modules.processing.log_msg") as log,
    ):
        with pytest.raises(RuntimeError) as raised:
            modules.processing._separate_stems_step(tmp_path / "in.wav", tmp_path / "sep")
    assert raised.value is failure
    assert any("AI Separation failed: separator crashed" in str(call.args[0]) for call in log.call_args_list)


def test_print_banner_shows_the_platform_and_hardware(capsys):
    with patch("modules.ui.platform.system", return_value="TestOS"), patch("modules.ui.platform.release", return_value="9"):
        modules.ui._print_banner("Test CPU", "Test GPU", "cpu")
    out = capsys.readouterr().out
    assert "Running on: TestOS 9" in out
    assert "=" * 60 + "\n\n" in out
    assert "Test CPU" in out
