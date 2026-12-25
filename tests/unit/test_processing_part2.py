"""Second half of the tests of ``test_processing`` (split to keep each file's maintainability index at or above 20)."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import modules.model_store
import modules.processing
import modules.utils


@patch("modules.processing.subprocess.check_output")
def test_get_video_duration_sec_success(mock_output):
    """Test get_video_duration_sec returns duration on success."""
    mock_output.return_value = b"123.45\n"
    result = modules.processing.get_video_duration_sec("video.mp4")
    assert result == 123.45


@patch("modules.processing.subprocess.check_output", new=MagicMock(side_effect=Exception("ffprobe error")))
def test_get_video_duration_sec_failure():
    """Test get_video_duration_sec returns None on failure."""
    result = modules.processing.get_video_duration_sec("missing.mp4")
    assert result is None


def test_get_output_suffix():
    assert modules.processing._get_output_suffix("hybrid") == "_Hybrid_Cleaned"
    assert modules.processing._get_output_suffix("denoise_only") == "_Denoised_Cleaned"
    assert modules.processing._get_output_suffix("unknown") == "_Hybrid_Cleaned"


@patch("modules.processing.attempt_cpu_run_with_retry")
@patch("modules.processing.is_valid_video")
def test_final_mux_single_audio_step(mock_valid_video, mock_retry, tmp_path):
    mock_valid_video.side_effect = iter([False] + [True] * 20)
    video = tmp_path / "video.mp4"
    video.write_text("video")
    processed_audio = tmp_path / "denoised.wav"
    processed_audio.write_text("audio")
    output = tmp_path / "final.mp4"

    def create_tmp(*_args, **_kwargs):
        tmp_mp4 = output.with_suffix(".tmp.mp4")
        tmp_mp4.write_text("fake video")
        return True

    mock_retry.side_effect = create_tmp

    modules.processing._final_mux_single_audio_step(video, processed_audio, output)
    assert output.exists()
    assert output.read_text() == "fake video"
    mock_retry.assert_called_once()


@patch("modules.processing.attempt_cpu_run_with_retry")
@patch("modules.processing.is_valid_video")
def test_final_mux_single_audio_step_uses_container_compatible_codec(mock_valid_video, mock_retry, tmp_path):
    mock_valid_video.side_effect = iter([False, True, False, True])
    video = tmp_path / "video.mp4"
    video.write_text("video")
    processed_audio = tmp_path / "denoised.wav"
    processed_audio.write_text("audio")
    mp4_output = tmp_path / "final.mp4"
    mov_output = tmp_path / "final.mov"

    def create_tmp(cmd_builder, threads, **_kwargs):
        cmd = cmd_builder(threads)
        Path(cmd[-1]).write_text("fake video")
        return True

    mock_retry.side_effect = create_tmp

    modules.processing._final_mux_single_audio_step(video, processed_audio, mp4_output)
    mp4_cmd = mock_retry.call_args_list[0][0][0](1)
    assert mp4_cmd[mp4_cmd.index("-c:a") + 1] == "aac"

    modules.processing._final_mux_single_audio_step(video, processed_audio, mov_output)
    mov_cmd = mock_retry.call_args_list[1][0][0](1)
    assert mov_cmd[mov_cmd.index("-c:a") + 1] == "pcm_f32le"


@patch("modules.processing.attempt_cpu_run_with_retry")
@patch("modules.processing.is_valid_video")
def test_final_mux_single_audio_step_invalid_tmp_output_cleans_up_and_raises(mock_valid_video, mock_retry, tmp_path):
    """Final remux should remove invalid tmp output and raise."""
    mock_valid_video.side_effect = [False, False]

    video = tmp_path / "video.mp4"
    video.write_text("video")
    processed_audio = tmp_path / "denoised.wav"
    processed_audio.write_text("audio")
    output = tmp_path / "final.mp4"
    tmp_output = output.with_suffix(".tmp.mp4")

    def create_tmp(*_args, **_kwargs):
        tmp_output.write_text("invalid video")
        return True

    mock_retry.side_effect = create_tmp

    with pytest.raises(Exception, match="Final Remux Failed: Output video invalid/empty."):
        modules.processing._final_mux_single_audio_step(video, processed_audio, output)

    assert not tmp_output.exists()
    assert not output.exists()
    mock_retry.assert_called_once()


@patch("modules.processing.is_valid_audio", new=MagicMock(return_value=True))
def test_denoise_full_audio_step_skip(tmp_path):
    original = tmp_path / "original.wav"
    original.write_text("audio")
    denoised_dir = tmp_path / "denoised"
    denoised_dir.mkdir()
    existing = denoised_dir / "existing.wav"
    existing.write_text("audio")

    result = modules.processing._denoise_full_audio_step(original, denoised_dir)
    assert result == existing


@patch("modules.processing.is_valid_audio", new=MagicMock(return_value=False))
def test_denoise_full_audio_step_failure_raises(tmp_path):
    original = tmp_path / "original.wav"
    original.write_text("audio")
    denoised_dir = tmp_path / "denoised"
    denoised_dir.mkdir()

    with patch.dict("sys.modules", {"audio_separator.separator": MagicMock()}):
        mock_sep_module = sys.modules["audio_separator.separator"]
        mock_sep_instance = mock_sep_module.Separator.return_value
        mock_sep_instance.separate.return_value = []

        with pytest.raises(RuntimeError, match="UVR-DeNoise failed for full-audio mode"):
            modules.processing._denoise_full_audio_step(original, denoised_dir)


@patch("modules.processing._extract_audio_step", new=MagicMock())
@patch("modules.processing._denoise_full_audio_step", new=MagicMock(side_effect=RuntimeError("denoise failed")))
@patch("modules.processing._align_stems")
@patch("modules.processing._final_mux_single_audio_step")
@patch("modules.processing.is_valid_video", new=MagicMock(side_effect=[False, False]))
def test_process_hybrid_audio_denoise_only_failure_returns_false(
    mock_final_mux,
    mock_align,
    tmp_path,
):
    video = tmp_path / "v.mp4"
    video.write_text("v")

    with patch("modules.processing.PROCESS_MODE", "denoise_only"):
        result = modules.processing.process_hybrid_audio(video, "GPU", target_output_dir=tmp_path)

    assert result is False
    mock_align.assert_not_called()
    mock_final_mux.assert_not_called()


@patch("modules.processing.is_valid_audio")
def test_verify_separation_output_patterns(mock_valid, tmp_path):
    """Test _verify_separation_output finds stems with different patterns."""
    sep_dir = tmp_path / "sep"
    sep_dir.mkdir()

    # Create files with different patterns
    v1 = sep_dir / "song_(Vocals)_stem.wav"
    v1.write_text("vocals")
    b1 = sep_dir / "song_(Instrumental)_stem.wav"
    b1.write_text("background")

    mock_valid.return_value = True

    vocals, background = modules.processing._verify_separation_output(sep_dir, tmp_path / "original.wav")
    assert vocals.name == "song_(Vocals)_stem.wav"
    assert "(Background)" in background.name


@patch("modules.processing.is_valid_audio")
def test_verify_separation_fallback_pattern2(mock_valid, tmp_path):
    """Test _verify_separation_output with pattern matching."""
    sep_dir = tmp_path / "sep"
    sep_dir.mkdir()

    # Create files with different naming patterns
    v_tagged = sep_dir / "song_(Vocals).wav"
    v_tagged.write_text("vocals")
    b_tagged = sep_dir / "song_(Instrumental).wav"
    b_tagged.write_text("background")

    mock_valid.return_value = True

    vocals, background = modules.processing._verify_separation_output(sep_dir, tmp_path / "original.wav")
    assert "(Vocals)" in vocals.name
    assert "(Background)" in background.name or "(Instrumental)" in background.name


@patch("modules.processing.shutil.copy")
@patch("modules.processing.is_valid_audio", new=MagicMock(return_value=True))
def test_handle_enhance_output_fallback(mock_copy, tmp_path):
    """Test _handle_enhance_output fallback when no output produced."""
    # Mock empty directory
    enhanced_dir = tmp_path / "enhanced"
    enhanced_dir.mkdir()

    vocals_wav = tmp_path / "vocals.wav"
    vocals_wav.write_text("vocals")

    mock_copy.return_value = None

    # When no files in enhanced_dir, should copy vocals to fallback
    result = modules.processing._handle_enhance_output(enhanced_dir, vocals_wav)

    assert "fallback" in result.name
    mock_copy.assert_called_once()


@patch("modules.processing.is_valid_audio")
def test_handle_enhance_output_success(mock_valid, tmp_path):
    """Test _handle_enhance_output with valid enhanced output."""
    enhanced_dir = tmp_path / "enhanced"
    enhanced_dir.mkdir()

    # Create an enhanced file
    enhanced_file = enhanced_dir / "vocals_enhanced.wav"
    enhanced_file.write_text("enhanced")

    vocals_wav = tmp_path / "vocals.wav"
    vocals_wav.write_text("vocals")

    mock_valid.return_value = True

    result = modules.processing._handle_enhance_output(enhanced_dir, vocals_wav)

    assert result == enhanced_file
    assert result.exists()


@patch("modules.processing._run_denoise_separator")
@patch("modules.processing.is_valid_audio", new=MagicMock(return_value=False))
def test_denoise_background_step_no_selection(mock_run_separator, tmp_path):
    """Test _denoise_background_step when no noise selection available."""
    bg_wav = tmp_path / "background.wav"
    bg_wav.write_text("background")
    denoised_dir = tmp_path / "denoised"
    denoised_dir.mkdir()

    # If separator path cannot select output, step falls back to raw background.
    mock_run_separator.return_value = bg_wav

    result = modules.processing._denoise_background_step(bg_wav, denoised_dir)

    # Should return original background when denoise not possible
    assert result == bg_wav
    mock_run_separator.assert_called_once()


@patch("modules.processing.is_valid_audio", new=MagicMock(return_value=True))
def test_separate_stems_exception_handling(tmp_path):
    """Test _separate_stems_step handles separation exceptions."""
    audio = tmp_path / "audio.wav"
    audio.write_text("audio")
    out_dir = tmp_path / "sep"
    out_dir.mkdir()

    # Mock the internal import of Separator
    with patch.dict("sys.modules", {"audio_separator.separator": MagicMock()}):
        mock_sep_module = sys.modules["audio_separator.separator"]
        mock_sep_instance = mock_sep_module.Separator.return_value
        # Mock separate to return empty list or anything that won't create files
        mock_sep_instance.separate.return_value = []

        # When no output files are created, should raise an exception
        with pytest.raises(Exception, match="Separation completed"):
            modules.processing._separate_stems_step(audio, out_dir)


@patch("modules.processing._run_denoise_separator")
@patch("modules.processing.is_valid_audio", new=MagicMock(return_value=False))
def test_denoise_background_step_success(mock_run_separator, tmp_path):
    """Test _denoise_background_step successful denoising."""
    bg_wav = tmp_path / "background.wav"
    bg_wav.write_text("background")
    denoised_dir = tmp_path / "denoised"
    denoised_dir.mkdir()

    # Create denoised output
    denoised = denoised_dir / "background_denoised.wav"
    denoised.write_text("denoised")
    mock_run_separator.return_value = denoised

    result = modules.processing._denoise_background_step(bg_wav, denoised_dir)
    assert result == denoised
    mock_run_separator.assert_called_once()


@patch("modules.processing.is_valid_video", new=MagicMock(return_value=True))
def test_final_mix_step_skip(tmp_path):
    """Test final_mix_step skips when output exists."""
    output = tmp_path / "output.mp4"
    output.write_text("output")

    with patch("modules.processing.log_msg"):
        modules.processing._final_mix_step(tmp_path / "video.mp4", tmp_path / "vocals.wav", tmp_path / "background.wav", output)


@patch("modules.processing.log_msg", new=MagicMock())
@patch("modules.processing.is_valid_audio", new=MagicMock(return_value=True))
def test_handle_enhance_output_with_valid_enhanced(tmp_path):
    """Test _handle_enhance_output selects valid enhanced file."""
    enhanced_dir = tmp_path / "enhanced"
    enhanced_dir.mkdir()

    # Create enhanced file
    enhanced_file = enhanced_dir / "vocals_enhanced.wav"
    enhanced_file.write_text("enhanced")

    vocals = tmp_path / "vocals.wav"
    vocals.write_text("vocals")

    result = modules.processing._handle_enhance_output(enhanced_dir, vocals)
    assert result == enhanced_file


@patch("modules.processing.is_valid_audio")
@patch("modules.processing.run_command_with_progress")
def test_denoise_with_audio_validation(mock_run, mock_valid, tmp_path):
    """Test denoise background validates audio properly."""
    bg_wav = tmp_path / "background.wav"
    bg_wav.write_text("background")

    # First call: check input valid (True)
    # No denoise output, so should return original
    mock_valid.return_value = True
    mock_run.return_value = None

    result = modules.processing._denoise_background_step(bg_wav, tmp_path)
    assert result.exists()


@patch("modules.processing.is_valid_audio", new=MagicMock(return_value=True))
@patch("modules.processing.is_valid_video", new=MagicMock(return_value=True))
def test_process_skip_no_reprocessing(tmp_path):
    """Test process skips when valid output already exists."""
    vid = tmp_path / "vid.mp4"
    vid.write_text("x")

    result = modules.processing.process_hybrid_audio(vid, "GPU", target_output_dir=tmp_path)
    assert result is True


@patch("modules.processing.is_valid_audio")
def test_extract_audio_step_cleans_up_tmp(mock_valid, tmp_path):
    """Test extract_audio_step cleans up tmp files when extraction output is invalid."""
    mock_valid.side_effect = [False, False]

    video = tmp_path / "video.mp4"
    video.write_text("video")
    output = tmp_path / "audio.wav"
    tmp_output = output.with_suffix(".tmp.wav")

    with patch("modules.processing.attempt_cpu_run_with_retry") as mock_retry:

        def create_bad_tmp(*_args, **_kwargs):
            tmp_output.write_text("bad")
            return True

        mock_retry.side_effect = create_bad_tmp

        with pytest.raises(Exception, match="Extraction failed"):
            modules.processing._extract_audio_step(video, output)

    assert not tmp_output.exists()
    assert not output.exists()


@patch("modules.processing.log_msg", new=MagicMock())
@patch("modules.processing.is_valid_audio")
def test_verify_separation_rename_background(mock_valid, tmp_path):
    """Test _verify_separation_output renames background file."""
    sep_dir = tmp_path / "sep"
    sep_dir.mkdir()

    # Create files needing rename
    v_file = sep_dir / "song_(Vocals).wav"
    v_file.write_text("vocals")
    b_file = sep_dir / "song_(Instrumental).wav"
    b_file.write_text("background")

    mock_valid.return_value = True

    vocals, background = modules.processing._verify_separation_output(sep_dir, tmp_path / "original.wav")

    # Verify background was renamed
    assert "(Background)" in background.name
    assert not b_file.exists()  # Original should be gone


@patch("modules.processing.is_valid_audio")
def test_handle_enhance_creates_fallback(mock_valid, tmp_path):
    """Test _handle_enhance_output creates fallback when no output."""
    mock_valid.return_value = True

    enhanced_dir = tmp_path / "enhanced"
    enhanced_dir.mkdir()

    vocals = tmp_path / "vocals.wav"
    vocals.write_text("vocals")

    # No enhanced files, should create fallback
    result = modules.processing._handle_enhance_output(enhanced_dir, vocals)

    assert result.exists()
    assert "fallback" in result.name


def test_purge_corrupted_model_file(tmp_path, monkeypatch):
    """Corrupt model file is purged from MODELS_DIR."""
    monkeypatch.setattr(modules.processing, "MODELS_DIR", tmp_path)
    corrupt_model = tmp_path / "corrupt_model.ckpt"
    corrupt_model.write_bytes(b"corrupt")
    monkeypatch.setattr(modules.model_store, "published_checksums", lambda: {"corrupt_model.ckpt": "0" * 64})

    modules.processing._purge_corrupted_model_file("corrupt_model.ckpt")
    assert not corrupt_model.exists()


@pytest.mark.parametrize(
    "model_name",
    ["../escaped.bin", "../../escaped.bin", "{abs}", "sub/../../escaped.bin"],
)
def test_purge_corrupted_model_file_never_leaves_model_store(tmp_path, monkeypatch, model_name):
    """A traversal or absolute model name from config must not unlink outside MODELS_DIR."""
    store = tmp_path / "models"
    store.mkdir()
    outside = tmp_path / "escaped.bin"
    outside.write_bytes(b"keep me")
    monkeypatch.setattr(modules.processing, "MODELS_DIR", store)

    modules.processing._purge_corrupted_model_file(model_name.format(abs=outside))
    assert outside.exists()


def test_load_separator_model_retries_after_purging_corrupt_file(tmp_path, monkeypatch):
    """If load_model fails initially, the corrupt file is purged and load_model is retried."""
    monkeypatch.setattr(modules.processing, "MODELS_DIR", tmp_path)
    corrupt_model = tmp_path / "model.onnx"
    corrupt_model.write_bytes(b"bad")
    monkeypatch.setattr(modules.model_store, "published_checksums", lambda: {"model.onnx": "0" * 64})

    mock_sep = MagicMock()
    mock_sep.load_model.side_effect = [RuntimeError("Corrupt ONNX file"), None]

    modules.processing._load_separator_model(mock_sep, "model.onnx")

    assert not corrupt_model.exists()
    assert mock_sep.load_model.call_count == 2
