"""Audio validation, atomic audio saves and per-thread problem counts in modules.utils."""

import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import modules.utils


@pytest.fixture
def mock_utils_sf(monkeypatch):
    mock_sf = MagicMock()
    monkeypatch.setattr(modules.utils, "sf", mock_sf)
    return mock_sf


def test_is_valid_audio_robust(tmp_path, mock_utils_sf):
    """Test audio validation."""
    p = tmp_path / "v.wav"
    p.write_text("x" * 1500)
    mock_ctx = mock_utils_sf.SoundFile.return_value.__enter__.return_value
    mock_ctx.frames = 50000  # > 0.1s
    mock_ctx.samplerate = 44100
    assert modules.utils.is_valid_audio(p) is True
    # Test internal check for non-existence logic is covered by is_valid_audio implementation
    assert modules.utils.is_valid_audio(tmp_path / "no") is False


def test_is_valid_audio_small_file(tmp_path):
    """Test is_valid_audio with small files."""
    # File smaller than 1KB
    small_file = tmp_path / "small.wav"
    small_file.write_text("x" * 500)
    assert modules.utils.is_valid_audio(small_file) is False


def test_is_valid_audio_zero_frames(tmp_path, mock_utils_sf):
    """Test is_valid_audio with zero frames."""
    p = tmp_path / "empty.wav"
    p.write_text("x" * 1500)
    mock_utils_sf.SoundFile.return_value.__enter__.return_value.frames = 0
    assert modules.utils.is_valid_audio(p) is False


def test_is_valid_audio_exception(tmp_path, mock_utils_sf):
    """Test is_valid_audio handles SoundFile exceptions."""
    p = tmp_path / "corrupt.wav"
    p.write_text("x" * 2000)
    mock_utils_sf.SoundFile.side_effect = Exception("Corrupt file")
    assert modules.utils.is_valid_audio(p) is False


def test_is_valid_audio_returns_false_when_soundfile_missing(tmp_path, monkeypatch):
    p = tmp_path / "missing_sf.wav"
    p.write_text("x" * 2000)
    monkeypatch.setattr(modules.utils, "sf", None)
    assert modules.utils.is_valid_audio(p) is False


def test_is_valid_audio_filesystem_oserror_fallback(tmp_path):
    """is_valid_audio should return False when file metadata checks raise OSError."""
    p = tmp_path / "oserror.wav"
    p.write_text("x" * 2000)

    with patch.object(Path, "exists", side_effect=OSError("exists failed")):
        assert modules.utils.is_valid_audio(p) is False

    with patch.object(Path, "exists", return_value=True), patch.object(Path, "stat", side_effect=OSError("stat failed")):
        assert modules.utils.is_valid_audio(p) is False


@patch("modules.utils.is_valid_audio", MagicMock(return_value=False))
def test_save_atomic_fail_cleanup(tmp_path, mock_utils_sf):
    """Test atomic save cleans up invalid temp file."""
    f = tmp_path / "test.wav"
    f.with_suffix(".tmp.wav").write_text("temp")
    mock_utils_sf.write.return_value = None
    modules.utils._save_audio_atomic(f, [], 44100)
    # Temp file should be unlinked
    assert not (f.with_suffix(".tmp.wav")).exists()


@patch("modules.utils.is_valid_audio")
def test_save_atomic_success(mock_valid, tmp_path, mock_utils_sf):
    """Test save_atomic_audio successful write."""
    # Create actual temp file to simulate successful write
    temp_file = tmp_path / "output.tmp.wav"
    temp_file.write_text("test data")

    # First call to is_valid_audio checks if temp is valid (True)
    # Second call checks if we should proceed
    mock_valid.return_value = True
    mock_utils_sf.write.return_value = None  # sf.write returns None on success

    output_file = tmp_path / "output.wav"

    # Call the function
    result = modules.utils._save_audio_atomic(str(output_file), b"test data", 44100)

    assert result is True
    assert output_file.exists()

    # Mock write was called
    assert mock_utils_sf.write.called


@pytest.mark.usefixtures("mock_utils_sf")
@patch("modules.utils.is_valid_audio")
def test_save_atomic_invalid_output(mock_valid, tmp_path):
    """Test save_atomic_file when output validation fails."""
    mock_valid.return_value = False

    output_file = tmp_path / "output.wav"

    # Should return False when invalid
    result = modules.utils._save_audio_atomic(str(output_file), b"test", 44100)
    assert result is False


def test_save_audio_atomic_returns_false_when_soundfile_missing(tmp_path, monkeypatch):
    dst = tmp_path / "missing_sf.wav"
    monkeypatch.setattr(modules.utils, "sf", None)
    assert modules.utils._save_audio_atomic(dst, b"data", 44100) is False


@patch("modules.utils.log_msg")
@patch("modules.utils.is_valid_audio", MagicMock(return_value=True))
def test_save_audio_atomic_replaces_existing_file(mock_log, tmp_path, mock_utils_sf):
    """Test atomic save removes existing destination before rename."""
    dst = tmp_path / "out.wav"
    dst.write_bytes(b"old")

    def _write_side_effect(path, *_args, **_kwargs):
        Path(path).write_bytes(b"new")

    mock_utils_sf.write.side_effect = _write_side_effect
    assert modules.utils._save_audio_atomic(dst, b"data", 44100) is True
    assert dst.read_bytes() == b"new"
    mock_log.assert_not_called()


@patch("modules.utils.log_msg")
def test_save_audio_atomic_exception_cleanup(mock_log, tmp_path, mock_utils_sf):
    """Test atomic save cleans up temp file on write exception."""
    dst = tmp_path / "broken.wav"
    temp = tmp_path / "broken.tmp.wav"
    temp.write_bytes(b"temp")

    mock_utils_sf.write.side_effect = RuntimeError("disk error")
    assert modules.utils._save_audio_atomic(dst, b"data", 44100) is False
    assert not temp.exists()
    assert mock_log.called


def test_thread_problem_count_is_kept_per_thread():

    counts = {}

    def worker(name, warnings):
        before = modules.utils.thread_problem_count()
        for _ in range(warnings):
            modules.utils.count_thread_problem()
        counts[name] = modules.utils.thread_problem_count() - before

    threads = [threading.Thread(target=worker, args=("a", 2)), threading.Thread(target=worker, args=("b", 0))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert counts == {"a": 2, "b": 0}
