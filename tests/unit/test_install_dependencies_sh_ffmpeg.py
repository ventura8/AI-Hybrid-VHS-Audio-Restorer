"""install_dependencies.sh provisions the FFmpeg the Windows installer pins, and the app finds it first."""

import re
from pathlib import Path
from unittest.mock import patch

import pytest

import modules.utils

ROOT = Path(__file__).resolve().parents[2]
SH = (ROOT / "install_dependencies.sh").read_text(encoding="utf-8")
PS1 = (ROOT / "install_dependencies.ps1").read_text(encoding="utf-8")
PLATFORMS = ("linux-amd64", "linux-arm64", "macos-amd64", "macos-arm64")


def _posix_version():
    return re.search(r'^FFMPEG_PIN_VERSION="([0-9.]+)"', SH, re.M).group(1)


def test_the_posix_pin_matches_the_windows_pin():
    windows = re.search(r"codexffmpeg/releases/download/([0-9.]+)/", PS1).group(1)
    assert _posix_version() == windows


@pytest.mark.parametrize("key", PLATFORMS)
def test_every_platform_is_pinned_by_url_and_two_sha256s(key):
    match = re.search(rf"^\s*{key}\) echo \"([^\"]+)\"", SH, re.M)
    url_path, ffmpeg_sha, ffprobe_sha = match.group(1).split()
    shas = [sha for sha in (ffmpeg_sha, ffprobe_sha) if re.fullmatch(r"[0-9a-f]{64}", sha)]
    assert url_path == f"{key.replace('-', '/')}/{url_path.split('/')[2].split('_')[0]}_{_posix_version()}"
    assert len(set(shas)) == 2


def test_the_download_is_checksum_verified_and_lands_in_the_venv():
    assert 'FFMPEG_BASE_URL="https://ffmpeg.martin-riedl.de/download"' in SH
    assert "checksum mismatch" in SH
    assert 'mv -f "$tmp/$tool" "$VENV_DIR/bin/$tool"' in SH


def test_no_system_or_homebrew_ffmpeg_is_accepted():
    step = SH.split("# Step 3: Provision", 1)[1].split("# Step 3b", 1)[0]
    assert "brew install ffmpeg" not in step
    assert "apt-get install -y ffmpeg" not in step
    assert 'FFMPEG_DETECTED="$VENV_DIR/bin/ffmpeg"' in step


def test_venv_ffmpeg_wins_over_the_system_copy_behind_a_symlinked_python(tmp_path):
    """A POSIX venv's python links to /usr/bin; the pinned .venv/bin/ffmpeg must still come first."""
    system_bin = tmp_path / "usr" / "bin"
    system_bin.mkdir(parents=True)
    (system_bin / "ffmpeg").write_text("distro", encoding="utf-8")
    venv_bin = tmp_path / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "ffmpeg").write_text("pinned", encoding="utf-8")
    venv_python = venv_bin / "python"
    real_python = system_bin / "python3.12"
    original_resolve = Path.resolve

    def fake_resolve(self, *args, **kwargs):
        return real_python if self == venv_python else original_resolve(self, *args, **kwargs)

    with patch("sys.executable", str(venv_python)), patch.object(Path, "resolve", fake_resolve):
        dirs = modules.utils._get_scripts_dirs(tmp_path)
    assert dirs.index(venv_bin) < dirs.index(system_bin)
    with patch("sys.platform", "linux"):
        assert modules.utils._resolve_binary("ffmpeg", dirs) == str(venv_bin / "ffmpeg")


def test_the_windows_pin_names_one_version_everywhere():
    step = PS1.split("# 3. Install FFmpeg Setup", 1)[1].split("# 3b.", 1)[0]
    pin = re.search(r'^\$ffmpegPinVersion = "([0-9.]+)"', step, re.M).group(1)
    urls = re.findall(r"ffmpeg-([0-9.]+)-essentials_build\.zip", step)
    assert len(urls) == 2
    assert set(urls) == {pin}
    assert re.search(r'^\s*\$expectedSha256 = "[0-9a-f]{64}"', step, re.M)


_PIN_CHECK_PRESENT = (
    "& $Path -version",
    "Test-PinnedFFmpegVersion -Path $localFFmpegPath -Version $ffmpegPinVersion",
    "Test-PinnedFFmpegVersion -Path $localFFprobePath -Version $ffmpegPinVersion",
    "if (-not $ffmpegCurrent)",
    r'Copy-Item "$bin\ffmpeg.exe" $VenvScripts -Force',
    r'Copy-Item "$bin\ffprobe.exe" $VenvScripts -Force',
)


def _ffmpeg_setup_step():
    return PS1.split("# 3. Install FFmpeg Setup", 1)[1].split("# 3b.", 1)[0]


def test_the_windows_installer_replaces_an_ffmpeg_from_another_pin():
    """A present ffmpeg.exe used to be kept whatever its version: both binaries are now version-checked."""
    step = _ffmpeg_setup_step()
    assert "if (-not (Test-Path $localFFmpegPath))" not in step
    for needle in _PIN_CHECK_PRESENT:
        assert needle in step
