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
    assert 'mv -f "$stage/ffmpeg" "$bin/ffmpeg"' in SH
    assert 'mv -f "$stage/ffprobe" "$bin/ffprobe"' in SH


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
    "Install-FFmpegPair -SourceDir $bin -TargetDir $VenvScripts",
)


def _ffmpeg_setup_step():
    return PS1.split("# 3. Install FFmpeg Setup", 1)[1].split("# 3b.", 1)[0]


def test_the_windows_installer_replaces_an_ffmpeg_from_another_pin():
    """A present ffmpeg.exe used to be kept whatever its version: both binaries are now version-checked."""
    step = _ffmpeg_setup_step()
    assert "if (-not (Test-Path $localFFmpegPath))" not in step
    for needle in _PIN_CHECK_PRESENT:
        assert needle in step


def _posix_function(name):
    return SH.split(f"{name}() {{", 1)[1].split("\n}\n", 1)[0]


def test_the_posix_pin_check_matches_the_exact_version():
    """9.10 and 9.1.1 are not 9.1: the version is bounded and its dots are literal, like the .ps1."""
    check = _posix_function("ffmpeg_venv_version_ok")
    assert 'grep -Eq "version ${FFMPEG_PIN_VERSION//./[.]}([^0-9.]|$)"' in check
    assert '"([^0-9.]|$)"' in PS1


def test_the_posix_pin_check_reads_the_whole_banner_without_a_pipe():
    """A pipe into head can SIGPIPE a correct binary under pipefail; the banner is captured whole."""
    check = _posix_function("ffmpeg_venv_version_ok")
    assert "| head" not in check and '"$1" -version |' not in check
    expected = ('first="$("$1" -version 2>/dev/null)" || return 1', "first=\"${first%%$'\\n'*}\"")
    assert all(line in check for line in expected) and check.rstrip().endswith('<<<"$first"')


def test_the_posix_installer_removes_the_stage_when_extraction_fails():
    stage = _posix_function("stage_pinned_tool")
    failed = stage.split("zipfile.ZipFile(sys.argv[1]).extract", 1)[0].rsplit("\n", 1)[1]
    assert failed.strip().startswith('if ! "$VENV_PY"')
    after = stage.split('|| ! chmod +x "$stage/$tool"; then', 1)[1]
    assert after.lstrip().startswith('rm -rf "$stage"')
    assert after.index('rm -rf "$stage"') < after.index("exit 1")


def test_the_posix_installer_verifies_both_tools_before_moving_either():
    pair = _posix_function("install_pinned_pair")
    ffprobe_staged = pair.index("stage_pinned_tool ffprobe")
    assert pair.index("stage_pinned_tool ffmpeg") < ffprobe_staged < pair.index('mv -f "$stage/ffmpeg"')
    assert "mv " not in _posix_function("stage_pinned_tool")


def test_the_posix_installer_restores_ffmpeg_when_ffprobe_cannot_move():
    pair = _posix_function("install_pinned_pair")
    assert 'cp -p "$bin/ffmpeg" "$stage/ffmpeg.bak"' in pair
    failed_probe = pair.split('if ! mv -f "$stage/ffprobe" "$bin/ffprobe"; then', 1)[1]
    assert 'mv -f "$stage/ffmpeg.bak" "$bin/ffmpeg"' in failed_probe
    assert "install_pinned_pair " in SH.split("# Step 3b", 1)[0]


def _ps1_function(name):
    return PS1.split(f"function {name} {{", 1)[1].split("\n}\n", 1)[0]


def test_the_windows_installer_stages_and_replaces_the_pair():
    pair = _ps1_function("Install-FFmpegPair")
    staged = pair.index("$ffprobeStaged -Force")
    assert pair.index("$ffmpegStaged -Force") < staged < pair.index("Move-Item $ffmpegStaged $ffmpegTarget")
    assert "Copy-Item $ffmpegTarget $ffmpegBackup -Force -ErrorAction Stop" in pair
    failed_probe = pair.split("Move-Item $ffprobeStaged $ffprobeTarget -Force -ErrorAction Stop", 1)[1]
    assert "Restore-FFmpegBackup -Target $ffmpegTarget -Backup $ffmpegBackup" in failed_probe.split("finally", 1)[0]
    assert "Move-Item $Backup $Target -Force -ErrorAction Stop" in _ps1_function("Restore-FFmpegBackup")


def test_the_windows_installer_removes_a_zip_that_fails_its_checksum():
    step = _ffmpeg_setup_step()
    mismatch = step.split("if ($actualSha256 -ne $expectedSha256) {", 1)[1].split("}", 1)[0]
    assert mismatch.index("Remove-Item $zip -Force") < mismatch.index("throw")
