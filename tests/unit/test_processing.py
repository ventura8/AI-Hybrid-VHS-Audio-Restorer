import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import modules.processing
import modules.utils

# ---------------------------------------------------------
# Processing Logic
# ---------------------------------------------------------


@patch("modules.processing.is_valid_audio", new=MagicMock(return_value=True))
@patch("modules.processing.is_valid_video", new=MagicMock(return_value=True))
def test_process_skip(tmp_path):
    """Test process skips when valid audio exists."""
    vid = tmp_path / "vid.mp4"
    vid.write_text("x")
    assert modules.processing.process_hybrid_audio(vid, "GPU", target_output_dir=tmp_path) is True


@patch("modules.processing.attempt_cpu_run_with_retry")
@patch("modules.processing.is_valid_audio")
def test_extract_audio_step(mock_valid, mock_retry, tmp_path):
    """Test audio extraction step."""
    mock_valid.side_effect = iter([False] + [True] * 20)
    video = tmp_path / "video.mp4"
    video.write_text("video data")
    output = tmp_path / "audio.wav"

    # Fix: Create tmp file via side_effect so rename works
    def create_tmp(*_args, **_kwargs):
        tmp_wav = output.with_suffix(".tmp.wav")
        tmp_wav.write_text("fake audio")
        return True

    mock_retry.side_effect = create_tmp

    modules.processing._extract_audio_step(video, output)
    mock_retry.assert_called_once()


@patch("modules.processing.attempt_cpu_run_with_retry")
@patch("modules.processing.is_valid_audio", new=MagicMock(return_value=True))
def test_extract_audio_step_skip(mock_retry, tmp_path):
    """Test audio extraction step skips when valid audio exists."""
    video = tmp_path / "video.mp4"
    video.write_text("video data")
    output = tmp_path / "audio.wav"
    output.write_text("existing audio")

    modules.processing._extract_audio_step(video, output)
    mock_retry.assert_not_called()


@patch("modules.processing.is_valid_audio")
def test_separate_stems_step_returns_vocals_and_background(mock_valid, tmp_path):
    """Separate stems should return both detected stem paths."""
    mock_valid.side_effect = iter([False] + [True] * 20)
    audio = tmp_path / "audio.wav"
    audio.write_text("audio data")
    out_dir = tmp_path / "sep_out"
    out_dir.mkdir()

    # Create expected output files
    vocal_file = out_dir / "audio_(Vocals)_model_bs_roformer_test.wav"
    vocal_file.write_text("vocals")
    back_file = out_dir / "audio_(Instrumental)_model_bs_roformer_test.wav"
    back_file.write_text("background")

    # Mock the internal import of Separator
    with patch.dict("sys.modules", {"audio_separator.separator": MagicMock()}):
        # We need to set up the mock class returned by the import
        mock_sep_module = sys.modules["audio_separator.separator"]
        mock_sep_instance = mock_sep_module.Separator.return_value
        mock_sep_instance.separate.return_value = ["v.wav", "b.wav"]

        result = modules.processing._separate_stems_step(audio, out_dir)

        # assert mock_retry.assert_called_once() # NOT called anymore
        assert len(result) == 2
        assert result[0] == vocal_file


@patch("modules.processing.is_valid_audio")
def test_separate_stems_step_renames_background_candidate(mock_valid, tmp_path):
    """The fallback background file should be renamed to the normalized background name."""
    mock_valid.side_effect = iter([False] + [True] * 20)
    audio = tmp_path / "audio.wav"
    audio.write_text("audio data")
    out_dir = tmp_path / "sep_out"
    out_dir.mkdir()

    vocal_file = out_dir / "audio_(Vocals)_model_bs_roformer_test.wav"
    vocal_file.write_text("vocals")
    back_file = out_dir / "audio_(Instrumental)_model_bs_roformer_test.wav"
    back_file.write_text("background")

    with patch.dict("sys.modules", {"audio_separator.separator": MagicMock()}):
        mock_sep_module = sys.modules["audio_separator.separator"]
        mock_sep_instance = mock_sep_module.Separator.return_value
        mock_sep_instance.separate.return_value = ["v.wav", "b.wav"]

        result = modules.processing._separate_stems_step(audio, out_dir)

        assert result[1].name == back_file.name.replace("(Instrumental)", "(Background)")
        assert result[1].exists()
        assert not back_file.exists()


@patch("modules.processing.attempt_run_with_retry")
@patch("modules.processing.is_valid_audio", new=MagicMock(return_value=True))
def test_separate_stems_step_skip(mock_retry, tmp_path):
    """Test stem separation skips when valid stems exist."""
    audio = tmp_path / "audio.wav"
    audio.write_text("d")
    out_dir = tmp_path / "sep_out"
    out_dir.mkdir()

    # Create both expected output files
    vocal_file = out_dir / "audio_(Vocals)_model_bs_roformer_test.wav"
    vocal_file.write_text("v")
    back_file = out_dir / "audio_(Instrumental)_model_bs_roformer_test.wav"
    back_file.write_text("b")

    result = modules.processing._separate_stems_step(audio, out_dir)
    mock_retry.assert_not_called()

    # Should have been renamed
    renamed_back = out_dir / "audio_(Background)_model_bs_roformer_test.wav"
    assert result[0] == vocal_file
    assert result[1] == renamed_back
    assert renamed_back.exists()
    assert not back_file.exists()


@patch("modules.processing.run_command_with_progress")
@patch("modules.processing.shutil.copy", new=MagicMock())
@patch("modules.processing.shutil.rmtree", new=MagicMock())
@patch("modules.processing.is_valid_audio", new=MagicMock(return_value=False))
@pytest.mark.parametrize(
    ("cuda_visible_device", "cuda_env"),
    [
        (None, {}),
        (
            "cuda:0",
            {
                "CUDA_VISIBLE_DEVICES": "2",
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "ORT_TENSORRT_FP16_ENABLE": "1",
            },
        ),
    ],
)
def test_enhance_vocals_step(mock_run, tmp_path, cuda_visible_device, cuda_env):
    """Test vocal enhancement step."""
    vocals = tmp_path / "vocals.wav"
    vocals.write_text("vocals data")
    out_dir = tmp_path / "enhanced"
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    # Create expected output
    out_dir.mkdir(exist_ok=True)
    enhanced = out_dir / "enhanced_vocals.wav"
    enhanced.write_text("enhanced")

    with patch("modules.processing.CUDA_VISIBLE_DEVICE", cuda_visible_device), patch("modules.processing.CUDA_ENV", cuda_env):
        modules.processing._enhance_vocals_step(vocals, out_dir, work_dir)

    mock_run.assert_called_once()
    args, kwargs = mock_run.call_args
    cmd = args[0]
    device_idx = cmd.index("--device")
    assert cmd[device_idx + 1] == cuda_visible_device
    assert kwargs["env"] == cuda_env


@patch("modules.processing.run_command_with_progress")
@patch("modules.processing.shutil.copy", new=MagicMock())
@patch("modules.processing.is_valid_audio", new=MagicMock(return_value=True))
def test_enhance_vocals_step_skip(mock_run, tmp_path):
    """Test enhance step skips when valid enhanced audio exists."""
    vocals = tmp_path / "vocals.wav"
    vocals.write_text("vocals")
    out_dir = tmp_path / "enhanced"
    out_dir.mkdir()
    existing = out_dir / "already_enhanced.wav"
    existing.write_text("already enhanced")
    work_dir = tmp_path / "work"

    result = modules.processing._enhance_vocals_step(vocals, out_dir, work_dir)
    mock_run.assert_not_called()
    assert result == existing


@patch("modules.processing.run_command_with_progress", new=MagicMock())
@patch("modules.processing.shutil.copy")
@patch("modules.processing.shutil.rmtree", new=MagicMock())
@patch("modules.processing.is_valid_audio", new=MagicMock(return_value=False))
def test_enhance_vocals_step_fallback(mock_cp, tmp_path):
    """Test enhance step fallback when no output is produced."""
    vocals = tmp_path / "vocals.wav"
    vocals.write_text("vocals data")
    out_dir = tmp_path / "enhanced"
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    # Don't create output - should trigger fallback
    out_dir.mkdir(exist_ok=True)
    # No files in out_dir

    result = modules.processing._enhance_vocals_step(vocals, out_dir, work_dir)
    # Should have used the fallback copy
    assert mock_cp.called
    assert "fallback" in str(result)


@patch("modules.processing.is_valid_audio")
def test_denoise_background_step(mock_valid, tmp_path):
    """Test background denoising step."""
    background = tmp_path / "background.wav"
    background.write_text("background data")
    out_dir = tmp_path / "denoised"
    out_dir.mkdir()

    # Create expected output
    denoised = out_dir / "background_(No Noise).wav"
    denoised.write_text("denoised")

    # Fix: Mock side_effect: [False (initial), True (found denoise)]
    mock_valid.side_effect = iter([False] + [True] * 20)

    # Mock audio_separator
    with patch.dict("sys.modules", {"audio_separator.separator": MagicMock()}):
        mock_sep_module = sys.modules["audio_separator.separator"]
        mock_sep_instance = mock_sep_module.Separator.return_value
        # Mock separate to return filename, though logic uses glob
        mock_sep_instance.separate.return_value = ["background_(No Noise).wav"]

        result = modules.processing._denoise_background_step(background, out_dir)
        assert "No Noise" in result.name


@patch("modules.processing.is_valid_audio")
def test_denoise_background_step_no_noise_selection(mock_valid, tmp_path):
    """Test denoise step selects (No Noise) variant."""
    # Initial validation must fail to force post-separation selection; sequence covers 2 initial files, then later valid checks.
    mock_valid.side_effect = [False, False, True, True, True, True]
    background = tmp_path / "background.wav"
    background.write_text("background data")
    out_dir = tmp_path / "denoised"
    out_dir.mkdir()

    # Create both regular and "No Noise" outputs
    regular = out_dir / "background_(Background)_denoised.wav"
    regular.write_text("regular")
    no_noise = out_dir / "background_(Background)_(No Noise).wav"
    no_noise.write_text("no noise")

    # Mock audio_separator
    with patch.dict("sys.modules", {"audio_separator.separator": MagicMock()}):
        mock_sep_module = sys.modules["audio_separator.separator"]
        mock_sep_instance = mock_sep_module.Separator.return_value
        mock_sep_instance.separate.return_value = []  # Return value ignored as we rely on glob

        result = modules.processing._denoise_background_step(background, out_dir)
        # Should prefer the (No Noise) version
        assert "No Noise" in result.name


@patch("modules.processing.is_valid_audio")
def test_denoise_background_step_fallback_to_regular(mock_valid, tmp_path):
    """Test denoise step falls back to regular when no (No Noise) exists."""
    mock_valid.side_effect = iter([False] + [True] * 20)
    background = tmp_path / "background.wav"
    background.write_text("background data")
    out_dir = tmp_path / "denoised"
    out_dir.mkdir()

    # Create only regular output (no "No Noise" variant)
    regular = out_dir / "background_(Background)_denoised.wav"
    regular.write_text("regular")

    # Mock audio_separator
    with patch.dict("sys.modules", {"audio_separator.separator": MagicMock()}):
        mock_sep_module = sys.modules["audio_separator.separator"]
        mock_sep_instance = mock_sep_module.Separator.return_value
        mock_sep_instance.separate.return_value = []

        result = modules.processing._denoise_background_step(background, out_dir)
        assert result == regular


@patch("modules.processing.attempt_run_with_retry", new=MagicMock())
@patch("modules.processing.is_valid_audio", new=MagicMock(return_value=False))
@patch("modules.processing.log_msg")
def test_denoise_background_step_fallback_to_raw(mock_log, tmp_path):
    """Test denoise step falls back to raw background when denoising fails."""
    background = tmp_path / "background.wav"
    background.write_text("background data")
    out_dir = tmp_path / "denoised"
    out_dir.mkdir()

    # No output files - should fall back to raw
    result = modules.processing._denoise_background_step(background, out_dir)
    assert result == background
    mock_log.assert_called()


@patch("modules.processing.attempt_run_with_retry")
@patch("modules.processing.is_valid_audio", new=MagicMock(side_effect=[True]))
def test_denoise_background_step_skip(mock_retry, tmp_path):
    """Test denoise step skips when valid denoised exists."""
    background = tmp_path / "background.wav"
    background.write_text("background")
    out_dir = tmp_path / "denoised"
    out_dir.mkdir()

    # Create existing valid denoised file
    existing = out_dir / "background_(Background)_denoised.wav"
    existing.write_text("denoised")

    result = modules.processing._denoise_background_step(background, out_dir)
    mock_retry.assert_not_called()
    assert result == existing


@patch("modules.processing._run_denoise_separator")
@patch("modules.processing.is_valid_audio", new=MagicMock(return_value=True))
def test_denoise_vocals_step(mock_run_sep, tmp_path):
    """Test denoise vocals step runs separator."""
    vocals = tmp_path / "vocals.wav"
    vocals.write_text("vocals")
    out_dir = tmp_path / "denoised_vocals"
    out_dir.mkdir()
    mock_run_sep.return_value = out_dir / "clean_vocals.wav"

    result = modules.processing._denoise_vocals_step(vocals, out_dir)
    mock_run_sep.assert_called_once()
    assert result.name == "clean_vocals.wav"


@patch("modules.processing.is_valid_audio", new=MagicMock(return_value=True))
def test_denoise_vocals_step_skip(tmp_path):
    """Test denoise vocals step skips when valid denoised exists."""
    vocals = tmp_path / "vocals.wav"
    vocals.write_text("vocals")
    out_dir = tmp_path / "denoised_vocals"
    out_dir.mkdir()
    existing = out_dir / "vocals_(No Noise).wav"
    existing.write_text("denoised")

    result = modules.processing._denoise_vocals_step(vocals, out_dir)
    assert result == existing


@patch("modules.processing.attempt_cpu_run_with_retry")
@patch("modules.processing.get_audio_duration_sec", new=MagicMock(return_value=60.0))
@patch("modules.processing.is_valid_video")
def test_final_mix_step(mock_is_valid_vid, mock_retry, tmp_path):
    """Test final mix step."""
    mock_is_valid_vid.side_effect = iter([False] + [True] * 20)
    video = tmp_path / "video.mp4"
    video.write_text("video")
    vocals = tmp_path / "vocals.wav"
    vocals.write_text("vocals")
    background = tmp_path / "background.wav"
    background.write_text("background")
    output = tmp_path / "final.mp4"

    def create_tmp(*_args, **_kwargs):
        tmp_mp4 = output.with_suffix(".tmp.mp4")
        tmp_mp4.write_text("fake video")
        return True

    mock_retry.side_effect = create_tmp

    modules.processing._final_mix_step(video, vocals, background, output)
    mock_retry.assert_called_once()


@patch("modules.processing._filter_precondition_step", new=MagicMock(side_effect=lambda orig, precond, *args, **kwargs: orig))
@patch("modules.processing._extract_audio_step", new=MagicMock())
@patch("modules.processing._separate_stems_step")
@patch("modules.processing._enhance_vocals_step", new=MagicMock())
@patch("modules.processing._denoise_background_step", new=MagicMock())
@patch("modules.processing._align_stems", new=MagicMock())
@patch("modules.processing._final_mix_step", new=MagicMock())
@patch("modules.processing.is_valid_audio", new=MagicMock(return_value=False))
@patch("modules.processing.shutil.rmtree", new=MagicMock())
@patch("modules.processing.shutil.copy", new=MagicMock())
def test_full_pipeline_coverage(s2, tmp_path):
    """Test full pipeline coverage."""
    v = tmp_path / "v.mp4"
    v.write_text("d")
    out = tmp_path / "out"
    out.mkdir()

    # Mock _separate_stems_step return
    s2.return_value = (Path("vocals.wav"), Path("back.wav"))

    with patch("modules.processing.PROCESS_MODE", "hybrid"):
        assert modules.processing.process_hybrid_audio(v, "GPU", out) is True

    # Re-run (resume) handled by test_process_skip but here for branch coverage in main func?
    # No, test_process_skip mocks is_valid_video for OUTPUT.
    # Here default is_valid mock might need to toggle to cover resume.
    # But assertions are simple.
    with patch("modules.processing.PROCESS_MODE", "hybrid"):
        assert modules.processing.process_hybrid_audio(v, "GPU", out) is True


@patch("modules.processing._filter_precondition_step", new=MagicMock(side_effect=lambda orig, precond, *args, **kwargs: orig))
@patch("modules.processing._extract_audio_step")
@patch("modules.processing._denoise_full_audio_step", return_value=Path("denoised.wav"))
@patch("modules.processing._align_stems")
@patch("modules.processing._final_mux_single_audio_step")
@patch("modules.processing._separate_stems_step")
@patch("modules.processing._enhance_vocals_step")
@patch("modules.processing._denoise_background_step")
@patch("modules.processing.is_valid_video", new=MagicMock(side_effect=[False, True]))
def test_process_hybrid_audio_denoise_only_mode(
    mock_background_denoise,
    mock_enhance,
    mock_separate,
    mock_final_mux,
    mock_align,
    mock_full_denoise,
    mock_extract,
    tmp_path,
):
    video = tmp_path / "v.mp4"
    video.write_text("v")

    with patch("modules.processing.PROCESS_MODE", "denoise_only"):
        result = modules.processing.process_hybrid_audio(video, "GPU", target_output_dir=tmp_path)

    assert result is True
    mock_extract.assert_called_once()
    mock_full_denoise.assert_called_once()
    mock_align.assert_called_once()
    mock_final_mux.assert_called_once()
    mock_separate.assert_not_called()
    mock_enhance.assert_not_called()
    mock_background_denoise.assert_not_called()


# Removed test_full_pipeline_denoise_only_mode as logic is pending reimplementation.


def test_get_audio_duration_sec(monkeypatch):
    """Test audio duration calculation."""
    mock_sf = MagicMock()
    monkeypatch.setattr(modules.processing, "sf", mock_sf)

    mock_ctx = MagicMock()
    mock_ctx.frames = 44100 * 10  # 10 seconds
    mock_ctx.samplerate = 44100
    mock_sf.SoundFile.return_value.__enter__.return_value = mock_ctx

    duration = modules.processing.get_audio_duration_sec(Path("test.wav"))
    assert duration == 10.0

    # Test exception handling
    mock_sf.SoundFile.side_effect = Exception("File not found")
    duration = modules.processing.get_audio_duration_sec(Path("nonexistent.wav"))
    # Note: exception in constructor means it raises before enter.
    assert duration is None


@patch("modules.processing.is_valid_video", return_value=False)
@patch("modules.processing.get_video_duration_sec", new=MagicMock(return_value=10.0))
@patch("modules.processing._extract_audio_step", new=MagicMock())
@patch("modules.processing._separate_stems_step")
@patch("modules.processing._enhance_vocals_step")
@patch("modules.processing._denoise_background_step")
@patch("modules.processing._align_stems", new=MagicMock())
@patch("modules.processing._final_mix_step", new=MagicMock())
def test_process_hybrid_audio_preservation(
    mock_denoise,
    mock_enhance,
    mock_sep,
    mock_valid,
    tmp_path,
    capsys,
):
    """Test preservation of work dir on verification failure."""
    video = tmp_path / "v.mp4"
    video.write_text("v")

    # Validation Sequence:
    # 1. Initial check (False -> proceed)
    # 2. Final cleanup check (False -> preserve)
    mock_valid.side_effect = [False, False]

    # Mock steps to return dummy paths
    mock_sep.return_value = (Path("v.wav"), Path("b.wav"))
    mock_enhance.return_value = Path("ev.wav")
    mock_denoise.return_value = Path("db.wav")

    # Enable Debug Logging for this test to capture the preservation message
    # Mocking modules.utils.DEBUG_LOGGING because log_msg is in utils and imports it.
    with patch("modules.processing.PROCESS_MODE", "hybrid"):
        with patch("modules.utils.DEBUG_LOGGING", True):
            modules.processing.process_hybrid_audio(video, "GPU")

    captured = capsys.readouterr()
    assert "Preservation: Keeping" in captured.out


@patch("modules.processing._filter_precondition_step", new=MagicMock(side_effect=lambda orig, precond, *args, **kwargs: orig))
@patch("modules.processing._extract_audio_step", new=MagicMock())
@patch("modules.processing._separate_stems_step", new=MagicMock(return_value=(Path("v.wav"), Path("b.wav"))))
@patch("modules.processing._enhance_vocals_step", new=MagicMock(return_value=Path("ev.wav")))
@patch("modules.processing._denoise_background_step", new=MagicMock(return_value=Path("db.wav")))
@patch("modules.processing._align_stems", new=MagicMock())
@patch("modules.processing._final_mix_step", new=MagicMock())
@patch("modules.processing.shutil.rmtree", new=MagicMock(side_effect=OSError("Access Denied")))
@patch("modules.processing.is_valid_video")
def test_process_rmtree_errors(
    mock_valid,
    tmp_path,
):
    """Test rmtree failure handling."""
    video = tmp_path / "v.mp4"
    video.write_text("v")
    # Mock video duration
    with patch("modules.processing.get_video_duration_sec", return_value=10.0):
        work_dir = video.parent / f".temp_work_{video.stem}"
        work_dir.mkdir(parents=True)

        # Validation: Start->False, Final->True (to trigger cleanup)
        mock_valid.side_effect = [False, True]

        with patch("modules.processing.PROCESS_MODE", "hybrid"):
            res = modules.processing.process_hybrid_audio(video, "GPU")
        assert res is True
        # If rmtree raised OSError, it should be caught in finally.
        # So no exception raised here.


def test_final_mix_missing_vocals(tmp_path):
    """Test final mix raises FileNotFoundError if vocals missing."""
    video = tmp_path / "v.mp4"
    voc = tmp_path / "v.wav"
    bg = tmp_path / "b.wav"
    out = tmp_path / "out.mp4"
    # Don't create files
    with pytest.raises(FileNotFoundError):
        modules.processing._final_mix_step(video, voc, bg, out)


def test_process_hybrid_audio_file_not_found(tmp_path, capsys):
    """Test process returns False if video file not found."""
    video = tmp_path / "nonexistent.mp4"
    res = modules.processing.process_hybrid_audio(video, "GPU")
    assert res is False
    captured = capsys.readouterr()
    assert "[Error] File not found" in captured.out


@patch("modules.processing._extract_audio_step", new=MagicMock(side_effect=Exception("Step Failed")))
@patch("modules.processing.get_video_duration_sec", new=MagicMock(return_value=10.0))
def test_process_hybrid_audio_error_handling(tmp_path, capsys):
    """Test process catches exception and returns False."""
    video = tmp_path / "v.mp4"
    video.write_text("v")
    res = modules.processing.process_hybrid_audio(video, "GPU")
    assert res is False
    captured = capsys.readouterr()
    assert "[Error] Processing failed: Step Failed" in captured.out


@patch("modules.processing.attempt_cpu_run_with_retry", new=MagicMock())
@patch("modules.processing.is_valid_video", new=MagicMock(return_value=False))  # Output invalid
@patch("modules.processing.get_audio_duration_sec", new=MagicMock(return_value=123))
def test_final_mix_step_failure(tmp_path):
    """Test final mix raises exception if output is invalid."""
    video = tmp_path / "v.mp4"
    voc = tmp_path / "v.wav"
    voc.touch()
    bg = tmp_path / "b.wav"
    bg.touch()
    out = tmp_path / "out.mp4"
    with pytest.raises(Exception, match="Final Mix Failed"):
        modules.processing._final_mix_step(video, voc, bg, out)

        # Should skip without errors
